#!/usr/bin/env python3
"""Compare paged FP8 insert and sparse gather with the installed vLLM."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


def fixture(ratio, page_rows, context):
    slots = [0, page_rows - 1, page_rows, None, 2 * page_rows - 1,
             page_rows + 1, 2 * page_rows, 2 * page_rows + 1, 3 * page_rows - 1]
    stride = max(1, ratio)
    positions = [stride - 1, 127, 255, 511, 65535, 65537, 524287, 524288, context - 1]
    values = torch.randn(len(slots), 512, generator=torch.Generator().manual_seed(142))
    # Exercise minimum scales, exact powers-of-two scale boundaries, ties
    # between FP8 codes, signed zeros, and subnormal codes in one row.
    edge = torch.tensor([448, -448, 1.0625, 1.1875, 2 ** -10, 3 * 2 ** -10, 0., -0.])
    for group, exponent in enumerate([-15, -14, -7, -1, 0, 1, 15]):
        values[1, group * 64:(group + 1) * 64] = edge.repeat(8) * 2. ** exponent
    values[0, :64] = 0
    values[2, :64] *= 2. ** -24
    values = values.bfloat16()
    keep = [s for s, p in zip(slots, positions) if s is not None and (p + 1) % stride == 0]
    return {
        "ratio": ratio, "pages": 3, "page_rows": page_rows,
        "slots": slots, "positions": positions,
        "latent": values.view(torch.int16).to(torch.int32).bitwise_and(0xffff).flatten().tolist(),
        "gather": keep[::-1] + [keep[0], keep[-1], keep[0]],
    }


def compare(fixture, actual, cfg, insert_reference, inverse_frequencies):
    rows = fixture["page_rows"]
    positions = torch.tensor(fixture["positions"], dtype=torch.long, device="cuda")
    slots = torch.tensor([s if s is not None else -1 for s in fixture["slots"]],
                         dtype=torch.long, device="cuda")
    stride = max(1, fixture["ratio"])
    by_page = actual["page_bytes"]
    assert by_page == (rows * 584 + 575) // 576 * 576
    raw = torch.zeros((fixture["pages"], by_page), dtype=torch.uint8, device="cuda")
    view = torch.as_strided(raw, (fixture["pages"], rows, 584), (by_page, 584, 1))
    compressed = fixture["ratio"] > 0
    yarn = cfg["rope_scaling"]
    rope = SimpleNamespace(
        base=cfg["compress_rope_theta"] if compressed else cfg["rope_theta"],
        rotary_dim=64,
        max_position_embeddings=(yarn["original_max_position_embeddings"]
                                 if compressed else cfg["max_position_embeddings"]),
        beta_fast=yarn["beta_fast"], beta_slow=yarn["beta_slow"], extrapolation_factor=1,
    )
    freq = inverse_frequencies(rope, yarn["factor"] if compressed else 1)
    start = positions // stride * stride
    angles = start[:, None].float() * freq.cuda()[None, :]
    table = torch.empty((max(fixture["positions"]) + 1, 64), device="cuda")
    table[start] = torch.cat((angles.cos(), angles.sin()), dim=-1)
    latent = torch.tensor(fixture["latent"], dtype=torch.int32).short().view(torch.bfloat16)
    insert_reference(latent.view(-1, 512).cuda(), positions, table, view, slots, stride)

    ref = raw.cpu()
    native = torch.tensor(actual["bytes"], dtype=torch.uint8).view_as(ref)
    fp8_and_scales = torch.ones_like(ref, dtype=torch.bool)
    expected = []
    for slot in fixture["gather"]:
        page, row = divmod(slot, rows)
        base = 576 * row
        fp8_and_scales[page, base + 448:base + 576] = False
        data = ref[page, base:base + 576]
        scale_offset = rows * 576 + row * 8
        scales = ref[page, scale_offset:scale_offset + 7].int() - 127
        decoded = (data[:448].view(torch.float8_e4m3fn).float().reshape(7, 64)
                   * torch.exp2(scales.float())[:, None]).bfloat16().flatten()
        expected.append(torch.cat((decoded, data[448:].view(torch.bfloat16))))

    expected = torch.stack(expected)
    gathered = torch.tensor(actual["gathered"], dtype=torch.int32).short().view(torch.bfloat16)
    gathered = gathered.view_as(expected)
    dequant_exact = bool(torch.equal(gathered[:, :448].view(torch.int16),
                                     expected[:, :448].view(torch.int16)))
    start_ref = expected[:, 448:].double()
    start_native = gathered[:, 448:].double()
    rel = ((start_native - start_ref).square().sum() / start_ref.square().sum()).sqrt().item()
    wrong_bytes = int((native[fp8_and_scales] != ref[fp8_and_scales]).sum())
    return {
        "ratio": fixture["ratio"], "pages": fixture["pages"], "rows_per_page": rows,
        "written_rows": len(fixture["gather"]) - 3, "gathered_rows": len(fixture["gather"]),
        "fp8_scale_and_padding_bytes_exact": not wrong_bytes, "different_bytes": wrong_bytes,
        "dequant_exact": dequant_exact, "rotary_relative_rms": rel,
        "rotary_exact_values": int((start_native == start_ref).sum()),
        "rotary_values": start_ref.numel(), "skip_and_repeat_exact": actual["skip_and_repeat_exact"],
        "passed": not wrong_bytes and dequant_exact and rel < 0.001 and actual["skip_and_repeat_exact"],
    }


def verify(binary, model):
    import inspect

    from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
        DeepseekV4ScalingRotaryEmbedding,
    )
    from vllm.models.deepseek_v4_1.common.ops.fused_compress_quant_cache import (
        rope_quant_insert,
    )

    cfg = json.loads((model / "config.json").read_text())["text_config"]
    fixtures = [fixture(r, n, cfg["max_position_embeddings"]) for r, n in [(0, 128), (2, 64), (1, 16)]]
    child = subprocess.run([binary, model], input=json.dumps(fixtures), text=True,
                           capture_output=True, timeout=60, check=False)
    if child.returncode:
        return {"passed": False, "probe_exit": child.returncode,
                "repeat_mismatch": "changed" in child.stderr}
    outputs = json.loads(child.stdout)
    checks = [
        compare(f, a, cfg, rope_quant_insert, DeepseekV4ScalingRotaryEmbedding._compute_inv_freq)
        for f, a in zip(fixtures, outputs, strict=True)
    ]
    reference = Path(inspect.getfile(rope_quant_insert))
    return {
        "checks": checks, "ampere": torch.cuda.get_device_capability() == (8, 0),
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "passed": all(x["passed"] for x in checks),
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    binary, model, receipt = map(Path, sys.argv[1:])
    try:
        result = verify(binary, model)
    except Exception as exc:
        frames = list(__import__("traceback").walk_tb(exc.__traceback__))
        result = {"passed": False, "error_type": type(exc).__name__,
                  "line": frames[-1][1], "site": frames[-1][0].f_code.co_name}
    with receipt.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    raise SystemExit(not result["passed"])
