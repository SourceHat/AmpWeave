"""Check paged QSA selection and attention against independent tensor equations."""

import io
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F


def data(base, rows, width, seed):
    pos = np.arange(base, base + rows, dtype=np.uint32)[:, None]
    col = np.arange(width, dtype=np.uint32)[None, :]
    x = (pos * np.uint32(0xA511E9B3)) ^ (col * np.uint32(0x63D83595)) ^ np.uint32(seed)
    x = (x ^ (x >> 16)) * np.uint32(0x7FEB352D)
    x = (x ^ (x >> 15)) * np.uint32(0x846CA68B)
    x = (((x ^ (x >> 16)) & 255).astype(np.float32) - 128) / np.float32(96)
    return torch.from_numpy(x).cuda()


def q8(x):
    s = x.bfloat16().float().reshape(*x.shape[:-1], -1, 32)
    scale = torch.where(s.abs().amax(-1, keepdim=True) == 0, 1,
                        (s.abs().amax(-1, keepdim=True) / 127).clamp_min(2 ** -24))
    scale = scale.half().float()
    words = (s / scale).round().clamp(-127, 127)
    return (words * scale).reshape_as(x).bfloat16().float()


def incumbent_q8(x):
    from exllamav3.ext import exllamav3_ext as ext

    x = x.half().contiguous()
    assert x.shape[-1] % 32 == 0
    codes = torch.empty((*x.shape[:-1], x.shape[-1] // 4), device=x.device, dtype=torch.int32)
    scales = torch.empty((*x.shape[:-1], x.shape[-1] // 32), device=x.device, dtype=x.dtype)
    out = torch.empty_like(x)
    ext.quant_cache_cont(x, codes, scales, 0.0)
    ext.dequant_cache_cont(codes, scales, out, 0.0)
    return out.float()


def rrms(x, y):
    assert x.shape == y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
    return ((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-20)).item()


@torch.inference_mode()
def check(binary, model, rotated=False):
    from exllamav3.model.config import Config
    from exllamav3.architecture.qwen4_exp import Qwen4ExpModel
    from exllamav3.modules import TransformerBlock

    cfg = json.loads((model / "config.json").read_text())["text_config"]
    keys = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    index = "model.language_model.layers.3.self_attn.indexer"
    h, d = cfg["hidden_size"], cfg["head_dim"]
    heads, kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    group = cfg["indexer_compress_ratio"]
    budget = cfg["indexer_budget"] // group
    torch.backends.cuda.matmul.allow_tf32 = False
    rotary = int(cfg["rope_parameters"]["partial_rotary_factor"] * d)
    theta = cfg["rope_parameters"]["rope_theta"]
    inv_freq = theta ** (-torch.arange(0, rotary, 2, device="cuda", dtype=torch.float32) / rotary)

    def norm_weight(which):
        k = f"{index}.{which}_layernorm.weight"
        with safe_open(model / keys[k], framework="pt", device="cpu") as p:
            return p.get_tensor(k).cuda().float() + 1

    nq, nk = norm_weight("q"), norm_weight("k")

    def norm_rope(raw, positions, w):
        a = raw.float()
        a = (a * (a.square().mean(-1, keepdim=True) + cfg["rms_norm_eps"]).rsqrt() * w).half()
        ang = positions[:, None, None] * inv_freq
        cos, sin = ang.cos().half(), ang.sin().half()
        x, y, rest = a.split((rotary // 2, rotary // 2, a.shape[-1] - rotary), -1)
        return torch.cat((x * cos - y * sin, y * cos + x * sin, rest), -1)

    args = ["--rotated-q8"] if rotated else []
    p = subprocess.run([binary, model, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=600, check=False)
    if p.returncode:
        return {"pass": False, "native_exit": p.returncode,
                "sites": [x for x in ("CUDA", "sparse", "append", "selection", "projection", "rewind")
                          if x.lower().encode() in p.stderr.lower()]}
    payload = io.BytesIO(p.stdout)
    end, rewind, replay, ih, iw, cache_bytes = map(int, payload.readline().split())
    size = end + replay
    qk = torch.zeros((2, size, ih + 1, iw), device="cuda", dtype=torch.half)
    k_cache = torch.zeros((2, size, kv, d), device="cuda")
    v_cache = torch.zeros_like(k_cache)
    stack = Qwen4ExpModel(Config.from_directory(str(model)))
    block = next(m for m in stack.modules if isinstance(m, TransformerBlock) and m.layer_idx == 3)
    projection = block.attn.qsa_indexer.index_qk_proj
    projection.load(torch.device("cuda:0"))
    cases = []
    precision = torch.float16 if rotated else torch.bfloat16
    roundtrip = incumbent_q8 if rotated else q8

    def read(count, dtype):
        want = np.dtype(dtype).itemsize * count
        b = payload.read(want)
        assert len(b) == want
        return np.frombuffer(b, dtype=dtype).copy()

    for line in payload:
        base, rows, slot, examine, changed = map(int, line.split())
        m = base + rows
        change = 0x17339E6D if changed else 0
        if slot:
            qk[slot, :base] = qk[0, :base]
            k_cache[slot, :base] = k_cache[0, :base]
            v_cache[slot, :base] = v_cache[0, :base]
        raw = torch.from_numpy(read(rows * (ih + 1) * iw, "<f2")).cuda()
        qk[slot, base:m] = raw.reshape(rows, ih + 1, iw)
        k_cache[slot, base:m] = roundtrip(data(base, rows, kv * d, 83 ^ change)).reshape(rows, kv, d)
        v_cache[slot, base:m] = roundtrip(data(base, rows, kv * d, 245 ^ change)).reshape(rows, kv, d)
        if not examine:
            continue
        ms = float(payload.readline())
        got_pools = [read(int(read(1, "<u4")[0]), "<u4") for _ in range(rows)]
        raw_bits = torch.from_numpy(read(rows * heads * d, "<u2").view(np.int16))
        got = raw_bits.view(precision).cuda().reshape(rows, heads, d)
        pos = torch.arange(base, m, device="cuda")
        qp = norm_rope(qk[slot, base:m, :ih], pos, nq)
        keys_raw = qk[slot, :m // group * group, ih].reshape(-1, group, iw)
        kp = norm_rope(keys_raw.float().mean(1, keepdim=True).half(),
                       torch.arange(len(keys_raw), device="cuda") * group, nk).squeeze(1)
        dots = F.linear(qp.float(), kp.float()).relu().sum(1) / math.sqrt(iw)
        dots = dots.half()
        mismatch, gap = 0, 0.
        ref_outputs = []
        bqueries = data(base, rows, heads * d, 1835 ^ change).to(precision).float()
        for r in range(rows):
            vis = base + r + 1
            full = vis // group
            expected = torch.argsort(dots[r, :full], descending=True, stable=True)[:budget]
            pools = torch.from_numpy(got_pools[r].astype(np.int64)).cuda()
            assert len(pools) == min(full, budget) and torch.unique(pools).numel() == len(pools)
            assert (pools < full).all()
            diff = int((~torch.isin(expected, pools)).sum().item())
            mismatch += diff
            if diff:
                gap = max(gap, float((dots[r, expected].min() - dots[r, pools].min()).item()))
            tok = (pools[:, None] * group + torch.arange(group, device="cuda")).flatten()
            tok = torch.cat((tok, torch.arange(full * group, vis, device="cuda")))
            q = bqueries[r].view(kv, heads // kv, d)
            k = k_cache[slot, tok].transpose(0, 1)
            v = v_cache[slot, tok].transpose(0, 1)
            ref_outputs.append(((q @ k.transpose(1, 2) / math.sqrt(d)).softmax(-1) @ v)
                               .view(heads, d).to(precision))
        x = data(base, rows, h, 15 ^ change).half().unsqueeze(0)
        projected = projection.forward(x, {}).reshape(-1)
        proj_rrms = rrms(raw, projected)
        attention_rrms = rrms(got, torch.stack(ref_outputs))
        cases.append({"first_position": base, "rows": rows, "restored": bool(slot),
                      "pool_mismatches": mismatch, "max_cutoff_score_gap": gap,
                      "projection_relative_rms": proj_rrms, "q8_attention_relative_rms": attention_rrms,
                      "selector_and_attention_ms": ms,
                      "pass": mismatch == 0 and proj_rrms <= 0.003
                              and attention_rrms <= (0.002 if rotated else 0.008)})
    assert len(cases) == 5
    return {"pass": all(r["pass"] for r in cases), "cases": cases,
            "index_bytes": cache_bytes, "pool_group": group, "rewind_rows": rewind,
            "rotated": rotated}


if __name__ == "__main__":
    binary, model, out = map(Path, sys.argv[1:4])
    try:
        result = check(binary, model, "--rotated-q8" in sys.argv[4:])
    except (AssertionError, KeyError, RuntimeError, OSError, ValueError,
            subprocess.SubprocessError, TypeError) as error:
        result = {"pass": False, "error_type": type(error).__name__,
                  "locations": [t.name for t in __import__("traceback").extract_tb(error.__traceback__)[-3:]]}
    out.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(not result["pass"])
