#!/usr/bin/env python3
"""Check compressed latent math against CPU softmax using the original norms."""

import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def verify(binary, root):
    child = subprocess.run([binary, root], capture_output=True, timeout=180, check=False)
    if child.returncode:
        return {"passed": False, "probe_exit": child.returncode,
                "split_mismatch": b"changed output" in child.stderr}
    config = json.loads((root / "config.json").read_text())["text_config"]
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    i = torch.arange(13 * 512, dtype=torch.int64)
    kv = ((i * 137 % 1601).float() - 800).reshape(13, 512) / 64
    gate = ((i * 281 % 2347).float() - 1173).reshape(13, 512) / 64
    results = []
    rows = json.loads(child.stdout)
    assert [row["layer"] for row in rows] == config["kv_source_layer_ids"]
    for row in rows:
        layer = row["layer"]
        ratio = config["compress_ratios"][layer]
        assert ratio == row["ratio"]
        name = f"layers.{layer}.attn.compressor.norm.weight"
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            norm = shard.get_tensor(name).float()
        if ratio == 2:
            grouped = kv[:12].view(-1, 2, 512)
            scores = gate[:12].view(-1, 2, 512)
            pooled = (grouped * torch.softmax(scores, dim=1)).sum(dim=1)
        else:
            pooled = kv
        expected = (pooled * (pooled.square().mean(dim=1, keepdim=True) + config["rms_norm_eps"]).rsqrt()
                    * norm).bfloat16()
        actual = torch.tensor(row.pop("bf16"), dtype=torch.int32).short().view(torch.bfloat16).view_as(expected)
        diff = actual.double() - expected.double()
        rel = (diff.square().sum() / expected.double().square().sum()).sqrt().item()
        results.append(dict(row, values=actual.numel(), exact=int((actual == expected).sum()), rel_rms=rel,
                            passed=rel < 0.002 and row["one_at_a_time_exact"] and row["aligned_resume_exact"]))
    return {"passed": all(row["passed"] for row in results), "owners": results}


if __name__ == "__main__":
    torch.set_num_threads(2)
    binary, model, receipt = map(Path, sys.argv[1:])
    try:
        result = verify(binary, model)
    except Exception as exc:
        result = {"passed": False, "error_type": type(exc).__name__}
    with receipt.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    raise SystemExit(not result["passed"])
