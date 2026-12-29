"""Compare native HY4 compression, recall and rollback with PyTorch."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import torch
from safetensors import safe_open
from torch.nn import functional as F


PAGE, DIM = 256, 128


def norm(x, gamma, eps):
    f = x.float()
    return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * gamma


def hidden(count, width, seed):
    i = torch.arange(count * width, device="cuda", dtype=torch.int64)
    return (((i * 73 + (i // 11) * 37 + 113 * seed + (i // width) * 17)
             % 521 - 260) / 256).bfloat16().reshape(count, width)


def packed_fp8(x, position, inv):
    angle = position.float().unsqueeze(-1) * inv
    even = x[..., 64::2].float()
    odd = x[..., 65::2].float()
    rot = torch.cat((even * angle.cos() - odd * angle.sin(),
                     odd * angle.cos() + even * angle.sin()), dim=-1)
    values = torch.cat((x[..., :64].float(), rot.bfloat16().float()), dim=-1)
    for step in (1, 2, 4, 8, 16, 32, 64):
        a, b = values.reshape(*x.shape[:-1], DIM // (2 * step), 2, step).unbind(-2)
        values = torch.stack((a + b, a - b), -2).reshape(x.shape)
    values *= 128 ** -0.5
    scale = (values.abs().amax(-1).clamp_min(1e-4) / 448).log2().ceil().exp2()
    bits = (values / scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return bits.float(), scale, bits.view(torch.uint8)


def compare(model, payload):
    cfg = json.loads((model / "config.json").read_bytes())["text_config"]
    files = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    layer = payload["layer"]
    root = f"model.layers.{layer}.self_attn."
    w = {}
    for part in ("q_a_proj.weight", "q_a_layernorm.weight",
                 "compressed_indexer.token_key_projection.weight",
                 "compressed_indexer.token_key_norm.weight",
                 "compressed_indexer.key_value_projection.weight",
                 "compressed_indexer.key_gate_projection.weight",
                 "compressed_indexer.intra_group_ape", "compressed_indexer.key_norm.weight",
                 "compressed_indexer.query_projection.weight",
                 "compressed_indexer.head_weight_projection.weight"):
        name = root + part
        with safe_open(model / files[name], framework="pt", device="cpu") as f:
            w[part.removeprefix("compressed_indexer.")] = f.get_tensor(name).cuda()
    eps = cfg["rms_norm_eps"]
    group = cfg["compressed_indexer_compress_ratio"]
    top = cfg["compressed_indexer_group_topk"]
    heads = cfg["compressed_indexer_num_attention_heads"]
    theta = cfg["rope_parameters"]["deepseek_sparse_attention"]["rope_theta"]
    inv = (1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))).cuda()
    history = [torch.empty((0, DIM), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    past_pos = [torch.empty(0, device="cuda", dtype=torch.int64) for _ in range(2)]
    page_rows = PAGE // group
    stride = ((DIM + 4) * page_rows + 127) // 128 * 128
    pages = [torch.tensor(p, device="cuda") for p in payload["pages"]]
    results = []
    for wave, case in enumerate(payload["cases"], start=1):
        count = sum(case["append"])
        x = hidden(count, cfg["hidden_size"], wave)
        phases = [torch.tensor(p, device="cuda")[:, 0] for p in case["positions"]]
        assert case["start"] == [len(h) for h in history]
        rows = norm(F.linear(x, w["token_key_projection.weight"]),
                    w["token_key_norm.weight"], eps).split(case["append"])
        trial = [torch.cat((a, b)) for a, b in zip(history, rows, strict=True)]
        positions = [torch.cat((a, b)) for a, b in zip(past_pos, phases, strict=True)]
        if wave > 1:
            q = norm(F.linear(x, w["q_a_proj.weight"]), w["q_a_layernorm.weight"], eps)
            q = F.linear(q, w["query_projection.weight"]).reshape(count, heads, DIM)
            query, qs, _ = packed_fp8(q, torch.cat(phases)[:, None], inv)
            weight = F.linear(x, w["head_weight_projection.weight"]).float()
            weight *= 1. / (heads * DIM) ** .5
            weight *= qs
            packed = torch.tensor(case["packed_index"], device="cuda",
                                  dtype=torch.uint8).reshape(-1, stride)
            got = torch.tensor(case["checks"]["physical_slots"], device="cuda").reshape(count, case["keys"])
            err = dict(code_bytes=0, scale_values=0, rms=0.0, wrong_rows=0,
                       differing_slots=0, checked_queries=count, checked_groups=0)
            offset = 0
            for lane, raw in enumerate(trial):
                groups = len(raw) // group
                window = raw[:groups * group].float().reshape(groups, group, DIM)
                values = F.linear(window, w["key_value_projection.weight"])
                logits = F.linear(window, w["key_gate_projection.weight"]) + w["intra_group_ape"]
                pooled = (values * logits.softmax(1)).sum(1)
                pooled = norm(pooled, w["key_norm.weight"], eps).bfloat16()
                ref, scale, bits = packed_fp8(pooled, positions[lane][:groups * group:group], inv)

                logical = torch.arange(groups, device="cuda")
                pg = pages[lane][logical // page_rows]
                local = logical % page_rows
                code_byte = local[:, None] * DIM + torch.arange(DIM, device="cuda")
                word = packed[pg[:, None], code_byte].contiguous()
                scale_byte = page_rows * DIM + local[:, None] * 4 + torch.arange(4, device="cuda")
                fp32 = packed[pg[:, None], scale_byte].contiguous().view(torch.float32).flatten()
                actual = word.view(torch.float8_e4m3fn).float() * fp32[:, None]
                expected = ref * scale[:, None]
                err["code_bytes"] += int((word != bits).sum())
                err["scale_values"] += int((fp32 != scale).sum())
                err["rms"] = max(err["rms"], float((actual - expected).norm() / expected.norm()))
                err["checked_groups"] += groups
                for r in range(case["append"][lane]):
                    i = offset + r
                    token = case["start"][lane] + r
                    if token < top * group:
                        logical = torch.arange(token + 1, device="cuda")
                    else:
                        current = token // group
                        scores = ((query[i] @ ref[:current].T).relu() * weight[i, :, None]).sum(0)
                        scores *= scale[:current]
                        winners = torch.argsort(scores, descending=True, stable=True)[:top - 1]
                        logical = (winners[:, None] * group + torch.arange(group, device="cuda")).flatten()
                        logical = torch.cat((logical, torch.arange(current * group, token + 1, device="cuda")))
                    want = pages[lane][logical // PAGE] * PAGE + logical % PAGE
                    observed = got[i, got[i] >= 0]
                    equal = torch.equal(want.sort().values, observed.sort().values)
                    err["wrong_rows"] += int(not equal)
                    err["differing_slots"] += int((~torch.isin(want, observed)).sum())
                offset += case["append"][lane]
            err.update({k: case["checks"][k] for k in ("finite", "host_plan_equal")})
            err["passed"] = (err["rms"] < .003 and err["wrong_rows"] == 0
                             and err["finite"] and err["host_plan_equal"])
            results.append(err)
        history = [v[:start + accepted] for v, start, accepted in
                   zip(trial, case["start"], case["accepted"], strict=True)]
        past_pos = [v[:len(h)] for v, h in zip(positions, history, strict=True)]
    return dict(passed=len(results) == 2 and all(r["passed"] for r in results), waves=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    try:
        uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        job = os.environ.get("AMPWEAVE_JOB_ID", os.environ.get("MESHIFY_JOB_ID", "")).strip()
        if not (job and uuid.startswith("GPU-") and "," not in uuid
                and torch.cuda.device_count() == 1):
            raise ValueError("expected an admitted single GPU")
        native = subprocess.run(
            [str(args.binary), str(args.model)], capture_output=True, check=False, timeout=360,
        )
        if native.returncode != 0:
            result = dict(passed=False, native_exit=native.returncode)
        else:
            torch.set_num_threads(2)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            with torch.inference_mode():
                result = compare(args.model, json.loads(native.stdout))
    except Exception as error:
        tb = error.__traceback__
        while tb.tb_next is not None:
            tb = tb.tb_next
        result = dict(passed=False, error_type=type(error).__name__,
                      site=tb.tb_frame.f_code.co_name, line=tb.tb_lineno)
    result["seconds"] = time.monotonic() - start
    with args.report.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
