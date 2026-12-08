#!/usr/bin/env python3
"""Compare the packed index projections with the installed EXL3 linear path."""

import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def samples(rows, dim, seed):
    i = torch.arange(rows * dim, dtype=torch.int64, device="cuda")
    return (((i * 37 + i // dim * 127 + i // 29 * seed) % 271 - 135).float() / 128).bfloat16().view(rows, dim)


def compare(native, ref, words):
    if words:
        value = torch.tensor(native, dtype=torch.int32).short().view(torch.bfloat16)
    else:
        value = torch.tensor(native, dtype=torch.float32)
    value = value.double().view(ref.shape)
    ref = ref.cpu().double()
    delta = value - ref
    norm = (delta.square().sum() / ref.square().sum().clamp_min(1e-30)).sqrt().item()
    return dict(values=ref.numel(), relative_rms=norm, max_abs=delta.abs().max().item(),
                identical=int((value == ref).sum()), passed=norm < 0.01)


def verify(binary, root):
    from vllm_exl3.exl3 import _dense_forward, make_linear_exl3

    child = subprocess.run([binary, root], capture_output=True, timeout=300, check=False)
    if child.returncode:
        return dict(passed=False, native_exit=child.returncode)
    records = json.loads(child.stdout)
    config = json.loads((root / "config.json").read_text())["text_config"]
    names = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def read(name):
        if name not in names:
            return None
        with safe_open(root / names[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name).cuda()

    def load(prefix):
        data = [read(f"{prefix}.{suffix}") for suffix in ("trellis", "suh", "svh", "mcg", "mul1")]
        return make_linear_exl3(*data)

    by_layer = {layer: [] for layer in config["index_source_layer_ids"]}
    for rec in records:
        by_layer[rec["layer"]].append(rec)
    checks = []
    for layer, cases in by_layer.items():
        assert [rec["rows"] for rec in cases] == [1, 2, 19]
        prefix = f"layers.{layer}.attn.indexer"
        q = load(f"{prefix}.wq_b")
        reduction = read(f"{prefix}.weights_proj.weight").bfloat16()
        k = load(f"{prefix}.wk") if layer in config["kv_source_layer_ids"] else None
        for case in cases:
            n = case["rows"]
            norm = samples(n, config["q_lora_rank"], 19)
            hidden = samples(n, config["hidden_size"], 43)
            q_expected = _dense_forward(q, norm.half()).bfloat16()
            r_expected = torch.nn.functional.linear(hidden, reduction).float()
            q_check = compare(case["query"], q_expected, True)
            r_check = compare(case["reduction"], r_expected, False)
            result = dict(layer=layer, rows=n, query=q_check, reducer=r_check,
                          passed=q_check["passed"] and r_check["relative_rms"] < 1e-5)
            if k is not None:
                latent = samples(n, config["head_dim"], 17)
                k_expected = _dense_forward(k, latent.half()).bfloat16()
                k_check = compare(case["key"], k_expected, True)
                result.update(key=k_check, passed=result["passed"] and k_check["passed"])
            else:
                assert case["key"] is None
            checks.append(result)
        del q, k, reduction
    source = Path(inspect.getfile(_dense_forward))
    return dict(passed=all(x["passed"] for x in checks), reference_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                checked_layers=len(by_layer), cases=checks)


if __name__ == "__main__":
    torch.set_num_threads(2)
    binary, model, path = map(Path, sys.argv[1:])
    try:
        with torch.inference_mode():
            result = verify(binary, model)
    except Exception as error:
        final = list(__import__("traceback").walk_tb(error.__traceback__))[-1]
        result = dict(passed=False, error_type=type(error).__name__, site=final[0].f_code.co_name, line=final[1])
    with path.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    raise SystemExit(not result["passed"])
