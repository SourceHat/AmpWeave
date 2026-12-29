"""Compare native HY4 MLA and the original Q8 cache with local references."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from safetensors import safe_open
from torch.nn import functional as F


PAGE, LATENT, ROPE, ROW_BYTES = 256, 512, 64, 672


def input_rows(rows, hidden, seed):
    i = torch.arange(rows * hidden, device="cuda", dtype=torch.int64)
    return (((i * 73 + (i // 11) * 37 + seed * 113) % 521 - 260) / 256
            ).to(torch.bfloat16).reshape(rows, hidden)


def norm(x, gamma, eps):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * gamma


def rotary(x, positions, config):
    i = torch.arange(0, ROPE, 2, dtype=torch.float32)
    freqs = (1.0 / (config["rope_theta"] ** (i / ROPE))).cuda()
    axes = torch.tensor(positions, dtype=torch.float32, device="cuda")
    angle = axes[:, :, None] * freqs
    c = angle.cos().to(x.dtype)
    s = angle.sin().to(x.dtype)
    # Select height and width axes according to the model's M-RoPE layout.
    for d, offset in enumerate((1, 2), start=1):
        section = slice(offset, config["mrope_section"][d] * 3, 3)
        c[:, 0, section] = c[:, d, section]
        s[:, 0, section] = s[:, d, section]
    c, s = c[:, :1, :].float(), s[:, :1, :].float()
    a, b = x[..., ::2].float(), x[..., 1::2].float()
    return torch.stack((a * c - b * s, b * c + a * s), dim=-1).flatten(-2).to(x.dtype)


def relative(native, reference):
    x, y = native.float(), reference.float()
    return float((x - y).norm() / y.norm().clamp_min(1e-12))


def compare(args, payload, ext, fused, eager):
    meta = json.loads((args.model / "config.json").read_bytes())["text_config"]
    lookup = json.loads((args.model / "model.safetensors.index.json").read_bytes())["weight_map"]
    for case in payload:
        layer = case["layer"]
        kind = meta["layer_types"][layer]
        assert kind == case["kind"]
        r = f"model.layers.{layer}.self_attn."
        w = {}
        for field in ("kv_a_proj_with_mqa.weight", "kv_a_layernorm.weight", "q_a_proj.weight",
                      "q_a_layernorm.weight", "q_b_proj.weight", "kv_b_proj.weight",
                      "linear_gate.weight", "o_proj.weight", "post_proj_norm.weight",
                      "learnable_sink_param"):
            with safe_open(args.model / lookup[r + field], framework="pt", device="cpu") as source:
                w[field] = source.get_tensor(r + field).cuda()
        dim = meta["hidden_size"]
        key = "swa_" if kind == "sliding_attention" else ""
        heads, nope, value = [meta[key + name] for name in
                              ("num_attention_heads", "qk_nope_head_dim", "v_head_dim")]
        eps = meta["rms_norm_eps"]
        rope = meta["rope_parameters"][kind]

        def project(x, pos):
            k, kr = F.linear(x, w["kv_a_proj_with_mqa.weight"]).split((LATENT, ROPE), -1)
            return norm(k, w["kv_a_layernorm.weight"], eps), rotary(kr[:, None, :], pos, rope)[:, 0]

        past_rows, new_rows = len(case["past_ids"]), len(case["new_ids"])
        x = input_rows(new_rows, dim, 2)
        k0, r0 = project(input_rows(past_rows, dim, 1), case["past_pos"])
        k1, r1 = project(x, case["new_pos"])
        encoded = (
            torch.empty((past_rows + new_rows, LATENT // 4), dtype=torch.int32, device="cuda"),
            torch.empty((past_rows + new_rows, LATENT // 32), dtype=torch.float16, device="cuda"),
            torch.cat((r0, r1)),
        )
        ext.quant_cache_cont(torch.cat((k0, k1)).half().contiguous(), encoded[0], encoded[1], 0.0)
        words = torch.tensor(case["encoded_in_write_order"], dtype=torch.uint8, device="cuda")
        observed = words.reshape(-1, ROW_BYTES)
        a = 0
        errors = []
        for plane in encoded:
            raw = plane.view(torch.uint8)
            b = a + raw.shape[-1]
            errors.append(int((observed[:, a:b] != raw).sum()))
            a = b
        pages = case["slots"] // PAGE
        ids = torch.tensor(case["past_ids"] + case["new_ids"], device="cuda")
        planes = tuple(
            torch.zeros((pages * PAGE, raw.shape[-1]), device="cuda", dtype=raw.dtype)
            .index_copy_(0, ids, raw).view(pages, PAGE, raw.shape[-1])
            for raw in encoded
        )
        width = max(map(len, case["selected"]))
        indices = torch.tensor(
            [row + [-1] * (width - len(row)) for row in case["selected"]],
            dtype=torch.int32, device="cuda",
        )
        q = F.linear(norm(F.linear(x, w["q_a_proj.weight"]), w["q_a_layernorm.weight"], eps),
                     w["q_b_proj.weight"]).reshape(new_rows, heads, nope + ROPE)
        qn, qr = q.split((nope, ROPE), -1)
        qr = rotary(qr, case["new_pos"], rope)
        qn, qr = qn[:, :, None, :], qr[:, :, None, :]
        p = w["kv_b_proj.weight"].view(heads, nope + value, LATENT)
        sinks = w["learnable_sink_param"]
        table = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(new_rows, 1)
        fast = fused(qn, qr, planes, table, indices, p, sinks)

        # Independently unpack selected rows and expand the K/V heads as in the eager control.
        gathered = [
            a.flatten(0, 1)[indices.clamp_min(0).long()].flatten(0, 1).contiguous() for a in planes
        ]
        keys = torch.empty((new_rows * width, LATENT), device="cuda", dtype=torch.float16)
        ext.dequant_cache_cont(gathered[0], gathered[1], keys, 0.0)
        local = torch.arange(width, device="cuda").expand_as(indices).masked_fill(indices < 0, -1)
        eager_attention = eager(
            qn, qr, keys.view(new_rows, width, LATENT).bfloat16(),
            gathered[2].view(new_rows, width, ROPE), p, local[:, None, :],
            torch.full((new_rows, 1), width - 1, device="cuda"), sinks,
        )

        def finish(y):
            y = y.transpose(1, 2).reshape(new_rows, heads * value).to(x.dtype)
            y = y * F.linear(x, w["linear_gate.weight"]).sigmoid()
            return norm(F.linear(y, w["o_proj.weight"]), w["post_proj_norm.weight"], eps)

        native = torch.tensor(case["output"], device="cuda", dtype=torch.uint16).view(torch.bfloat16).reshape_as(x)
        fast, expanded = finish(fast), finish(eager_attention)
        rms_fast = relative(native, fast)
        rms_expanded = relative(native, expanded)
        controls = relative(fast, expanded)
        flags = {k: case[k] for k in ("repeat_exact", "cache_repeat_exact", "copy_exact", "sink_only_zero")}
        yield dict(
            layer=layer, kind=kind, heads=heads, queries=new_rows, selected_keys=width,
            cache_rows=past_rows + new_rows, mismatched_code_bytes=errors[0],
            mismatched_scale_bytes=errors[1], mismatched_rotary_bytes=errors[2],
            fused_relative_rms=rms_fast, expanded_relative_rms=rms_expanded,
            reference_spread=controls, **flags,
            passed=all(flags.values()) and not any(errors) and rms_fast < 0.015 and rms_expanded < 0.02,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="Directory with the HY4 reference operators")
    parser.add_argument("--exl3", type=Path, required=True)
    parser.add_argument("--extension", type=Path, required=True)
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
            [str(args.binary), str(args.model)], capture_output=True, check=False, timeout=300,
        )
        if native.returncode != 0:
            result = dict(passed=False, native_exit=native.returncode)
        else:
            sys.path[:0] = [str(args.reference), str(args.exl3), str(args.extension)]
            from exllamav3.ext import exllamav3_ext as ext
            from hy4_paged_attention import attention as fused
            from mla_eager_reference import projected_attention as eager

            torch.set_num_threads(2)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            with torch.inference_mode():
                cases = list(compare(args, json.loads(native.stdout), ext, fused, eager))
            result = dict(passed=len(cases) == 2 and all(c["passed"] for c in cases), cases=cases)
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
