#!/usr/bin/env python3
"""Check DeepSeek's delayed residual mixing against a double-precision reference."""

import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def sample(size, seed):
    i = torch.arange(size, dtype=torch.int64)
    return (((i * 53 + (i // 41) * 13 + seed * 37) % 257) / 128 - 1)


def stats(actual, expected, *, words=True):
    if words:
        actual = torch.tensor(actual, dtype=torch.int32).short().view(torch.bfloat16)
    else:
        actual = torch.tensor(actual, dtype=torch.float32)
    expected = expected.flatten()
    d = actual.double() - expected.double()
    relative_rms = (d.square().sum() / expected.double().square().sum().clamp_min(1e-30)).sqrt()
    return dict(count=actual.numel(), exact=int((actual == expected).sum()),
                max_abs=d.abs().max().item(), relative_rms=relative_rms.item())


def verify(binary, model):
    config = json.loads((model / "config.json").read_text())["text_config"]
    files = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    hidden, streams = config["hidden_size"], config["hc_mult"]
    eps, rms_eps = config["hc_eps"], config["rms_norm_eps"]

    def read(name):
        with safe_open(model / files[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name).double()

    def collapse(state, pre, key):
        merged = state[:, 0] if pre is None else (pre[:, :, None] * state).sum(dim=1)
        merged = merged.bfloat16().double()
        return (merged * (merged.square().mean(dim=-1, keepdim=True) + rms_eps).rsqrt()
                * read(key)).bfloat16()

    results = []
    for rows in (1, 9):
        native = subprocess.run([binary, model, str(rows)], capture_output=True, timeout=90)
        if native.returncode:
            return dict(passed=False, rows=rows, native_exit=native.returncode)
        receipt = json.loads(native.stdout)
        state = sample(rows * streams * hidden, 19).view(rows, streams, hidden).bfloat16().double()
        pre = None
        for index, ((layer, site), obs) in enumerate(zip(
            ((0, "attn"), (0, "ffn"), (1, "attn")), receipt["trace"], strict=True
        )):
            norm = collapse(state, pre, f"layers.{layer}.{site}_norm.weight")
            prefix = f"layers.{layer}.hc_{site}"
            flat = state.flatten(1)
            scores = (flat @ read(prefix + "_fn").T) * (
                flat.square().mean(-1, keepdim=True) + rms_eps
            ).rsqrt()
            a, b, c = read(prefix + "_scale")
            base = read(prefix + "_base")
            pre = (scores[:, :streams] * a + base[:streams]).sigmoid() + eps
            post = (scores[:, streams:2 * streams] * b + base[streams:2 * streams]).sigmoid() * 2
            comb = (scores[:, 2 * streams:] * c + base[2 * streams:]).view(rows, streams, streams)
            comb = comb.softmax(dim=-1) + eps
            for repeat in range(config["hc_sinkhorn_iters"]):
                if repeat:
                    comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
                comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
            branch = sample(rows * hidden, 23 + index).view(rows, hidden).bfloat16().double()
            mixed = comb.transpose(1, 2) @ state + post[:, :, None] * branch[:, None, :]
            state = mixed.bfloat16().double()
            results.append(dict(rows=rows, layer=layer, stage=site,
                                normalized=stats(obs["input"], norm),
                                carry=stats(obs["pre"], pre, words=False),
                                streams=stats(obs["streams"], state.bfloat16())))
        results.append(dict(rows=rows, stage="final",
                            normalized=stats(receipt["output"], collapse(state, pre, "norm.weight"))))
    return dict(passed=all(m["relative_rms"] <= 0.005
                           for r in results for m in r.values() if isinstance(m, dict)),
                cases=results)


if __name__ == "__main__":
    torch.set_num_threads(2)
    binary, model, path = map(Path, sys.argv[1:4])
    try:
        result = verify(binary, model)
    except Exception as error:
        trace = error.__traceback__
        while trace.tb_next is not None:
            trace = trace.tb_next
        result = dict(passed=False, error_type=type(error).__name__,
                      site=trace.tb_frame.f_code.co_name, line=trace.tb_lineno)
    with path.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    raise SystemExit(not result["passed"])
