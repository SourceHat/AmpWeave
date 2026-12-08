#!/usr/bin/env python3
"""Original EXL3 projections and independent sparse attention for three DeepSeek layers."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open


def sample(start, rows, hidden, seed):
    pos = torch.arange(start, start + rows, dtype=torch.int64, device="cuda")[:, None]
    i = pos * hidden + torch.arange(hidden, device="cuda")[None, :]
    return (((i * 37 + pos * 127 + i // 29 * seed + seed * 19) % 271 - 135).float() / 128).bfloat16()


def norm(x, w, eps):
    x = x.float()
    return (x * (x.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * w.float()).bfloat16()


def rotate(x, pos, angles, inverse=False):
    tail = x[..., -64:].float().reshape(*x.shape[:-1], 32, 2)
    cs = angles[pos].view(len(pos), *([1] * (x.ndim - 2)), 64)
    c, s = cs[..., :32], cs[..., 32:]
    if inverse:
        s = -s
    a, b = tail[..., 0], tail[..., 1]
    out = torch.stack((a * c - b * s, b * c + a * s), dim=-1)
    return torch.cat((x[..., :-64], out.flatten(-2).bfloat16()), dim=-1)


def cache_rows(kv, pos, angles, ratio, insert):
    rows = kv.shape[0]
    if not rows:
        return kv
    page = 32
    raw = torch.zeros(((rows + page - 1) // page, page, 584), dtype=torch.uint8, device="cuda")
    insert(kv, pos, angles, raw, torch.arange(rows, dtype=torch.long, device="cuda"), ratio)
    flat = raw.view(raw.size(0), -1)
    data = flat[:, :page * 576].reshape(-1, 576)[:rows]
    exp = flat[:, page * 576:].reshape(-1, 8)[:rows, :7].float() - 127
    nope = data[:, :448].contiguous().view(torch.float8_e4m3fn).float().reshape(rows, 7, 64)
    nope = (nope * torch.exp2(exp)[:, :, None]).bfloat16().flatten(1)
    rope = data[:, 448:].contiguous().view(torch.bfloat16)
    return torch.cat((nope, rope), dim=-1)


def stats(words, reference, tolerance):
    actual = torch.tensor(words, dtype=torch.int32).short().view(torch.bfloat16).double()
    reference = reference.cpu().double().flatten()
    assert actual.shape == reference.shape
    difference = actual - reference
    rms = (difference.square().sum() / reference.square().sum().clamp_min(1e-30)).sqrt().item()
    return dict(values=actual.numel(), relative_rms=rms, max_abs=difference.abs().max().item(),
                exact=int((actual == reference).sum()), passed=rms <= tolerance)


def case_data(layer, window):
    if layer == 0:
        first = window + 5
        return [
            [(0, 0, first, 11, first)],
            [(0, first, 4, 13, 2), (1, first, 3, 17, 3)],
            [(0, first + 2, 1, 19, 1), (1, first + 3, 1, 23, 1)],
        ]
    counts = [1, 3, 1, 9, 4] if layer == 2 else [3, 14, 3]
    base, batches = 0, []
    for n in counts:
        batches.append([(0, base, n, 29, n)])
        base += n
    return batches


def verify(binary, model, reconstruct_small=False):
    from vllm_exl3.exl3 import _dense_forward, make_linear_exl3
    from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import DeepseekV4ScalingRotaryEmbedding
    from vllm.models.deepseek_v4_1.common.ops.fused_compress_quant_cache import rope_quant_insert

    native = subprocess.run([binary, model], capture_output=True, timeout=300, check=False)
    if native.returncode:
        sites = ("DeepSeek window", "DeepSeek FP8", "DeepSeek compressed",
                 "DeepSeek attention", "cuBLAS", "EXL3", "CUDA")
        recognized = [name for name in sites if name.encode() in native.stderr]
        return dict(passed=False, native_exit=native.returncode, recognized_sites=recognized)
    cfg = json.loads((model / "config.json").read_text())["text_config"]
    archive = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    h, dim, heads = cfg["hidden_size"], cfg["head_dim"], cfg["num_attention_heads"]
    window, eps = cfg["sliding_window"], cfg["rms_norm_eps"]
    groups = cfg["o_groups"]
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def read(name):
        if name not in archive:
            return None
        with safe_open(model / archive[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name).cuda()

    def mat(prefix):
        return make_linear_exl3(*(read(f"{prefix}.{s}") for s in ("trellis", "suh", "svh", "mcg", "mul1")))

    def linear(pack, x, raw=False):
        input = x.contiguous().half()
        if reconstruct_small and input.shape[0] <= 2:
            output = pack.forward(input, {"reconstruct": True}, out_dtype=torch.float32)
        else:
            output = _dense_forward(pack, input)
        return output if raw else output.bfloat16()

    rotary = cfg["rope_scaling"]
    layers = []
    for case in json.loads(native.stdout):
        layer = case["layer"]
        ratio = case.get("ratio", 0)
        theta = cfg["compress_rope_theta"] if ratio else cfg["rope_theta"]
        inv = SimpleNamespace(base=theta, rotary_dim=64,
                              max_position_embeddings=rotary["original_max_position_embeddings"],
                              beta_fast=rotary["beta_fast"], beta_slow=rotary["beta_slow"], extrapolation_factor=1)
        freq = DeepseekV4ScalingRotaryEmbedding._compute_inv_freq(inv, rotary["factor"] if ratio else 1).cuda()
        ph = torch.arange(window + 32, device="cuda", dtype=torch.float32)[:, None] * freq[None, :]
        angles = torch.cat((ph.cos(), ph.sin()), dim=1)
        prefix = f"layers.{layer}.attn"
        qa, qb, kv, ob = (mat(f"{prefix}.{name}") for name in ("wq_a", "wq_b", "wkv", "wo_b"))
        oa = [mat(f"{prefix}.wo_a.slice.{g}") for g in range(groups)]
        qnorm, knorm, sinks = (read(f"{prefix}.{name}") for name in ("q_norm.weight", "kv_norm.weight", "attn_sink"))
        ck = mat(f"{prefix}.compressor.wkv") if ratio else None
        cg = mat(f"{prefix}.compressor.wgate") if ratio == 2 else None
        cn = read(f"{prefix}.compressor.norm.weight") if ratio else None
        dedicated, pooled, projected, gates = {}, None, None, None
        closed, cases = 0, []
        for i, (req, obs) in enumerate(zip(case_data(layer, window), case["checks"], strict=True)):
            if not ratio and i == 1:
                dedicated[1] = dedicated[0].clone()
            x = torch.cat([sample(start, rows, h, seed) for _, start, rows, seed, _ in req])
            positions = torch.cat([torch.arange(start, start + rows, device="cuda")
                                   for _, start, rows, _, _ in req])
            qr = norm(linear(qa, x), qnorm, eps)
            q = rotate(linear(qb, qr).view(-1, heads, dim), positions, angles)
            normalized_key = norm(linear(kv, x), knorm, eps)
            new_keys = cache_rows(normalized_key, positions, angles, 1, rope_quant_insert)
            result = {}
            if ratio:
                v = linear(ck, x, raw=True)
                projected = v if projected is None else torch.cat((projected, v))
                if ratio == 2:
                    w = linear(cg, x, raw=True)
                    gates = w if gates is None else torch.cat((gates, w))
                complete = projected.shape[0] // ratio
                part = projected[closed * ratio:complete * ratio].view(-1, ratio, dim)
                if ratio == 2:
                    logits = gates[closed * ratio:complete * ratio].view_as(part)
                    part = (part * logits.softmax(dim=1)).sum(dim=1)
                else:
                    part = part[:, 0, :]
                latents = norm(part, cn, eps)
                if latents.numel():
                    loc = torch.arange(closed, complete, device="cuda") * ratio + ratio - 1
                    cnew = cache_rows(latents, loc, angles, ratio, rope_quant_insert)
                    pooled = cnew if pooled is None else torch.cat((pooled, cnew))
                    result["compressor"] = stats(obs["compressor"], latents, 0.015)
                else:
                    assert obs["compressor"] is None
                closed = complete
            attended, offset = [], 0
            for slot, start, rows, _, accept in req:
                old = dedicated.get(slot, new_keys[:0])
                assert old.shape[0] == start
                history = torch.cat((old, new_keys[offset:offset + rows]))
                for j in range(rows):
                    end = start + j + 1
                    keys = history[max(0, end - window):end]
                    if ratio and end // ratio:
                        keys = torch.cat((keys, pooled[:end // ratio]))
                    keys = keys.double()
                    score = (q[offset + j].double() @ keys.T) * (dim ** -0.5)
                    score = torch.cat((score, sinks.double()[:, None]), dim=-1)
                    attended.append((score.softmax(dim=-1)[:, :-1] @ keys).bfloat16())
                dedicated[slot] = history[:start + accept]
                offset += rows
            o = rotate(torch.stack(attended), positions, angles, inverse=True).flatten(1)
            y = linear(ob, torch.cat([linear(m, g) for m, g in zip(oa, o.chunk(groups, dim=1), strict=True)], dim=1))
            probes = obs["probes"]
            result.update(low_rank=stats(obs["low_rank"], qr[probes], 0.015),
                          query=stats(obs["query"], q[probes], 0.015),
                          key=stats(obs["key"], normalized_key[probes], 0.015),
                          output=stats(obs["output"], y[probes], 0.02))
            passed = all(v["passed"] for v in result.values())
            cases.append(dict(rows=x.shape[0], measured_rows=len(probes), passed=passed, **result))
        layer_pass = (case["window_positions_exact"] and case.get("short_index_exact", True)
                      and all(x["passed"] for x in cases))
        layers.append(dict(layer=layer, compression=ratio, passed=layer_pass, cases=cases))
    return dict(passed=all(x["passed"] for x in layers), layers=layers,
                reconstructed_reference_for_rows_le_two=reconstruct_small)


if __name__ == "__main__":
    torch.set_num_threads(2)
    binary, model, path = map(Path, sys.argv[1:4])
    try:
        with torch.inference_mode():
            result = verify(binary, model, "--reconstruct-reference" in sys.argv[4:])
    except Exception as error:
        location = list(__import__("traceback").walk_tb(error.__traceback__))[-1]
        result = dict(passed=False, error_type=type(error).__name__, site=location[0].f_code.co_name, line=location[1])
    with path.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    raise SystemExit(not result["passed"])
