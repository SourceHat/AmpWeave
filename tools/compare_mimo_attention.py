#!/usr/bin/env python3
"""Compare AmpWeave with EXL3 projections and FP32 attention on the same MiMo pack."""

import argparse
import contextlib
import gc
import io
import json
import math
import os
import re
import subprocess
from pathlib import Path


TOKENS = 260


def reference(checkpoint, report, transformer=False):
    import torch
    from exllamav3 import Config, Model

    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    metadata = json.loads((checkpoint / "config.json").read_text())
    cfg = Config.from_directory(str(checkpoint))
    model = Model.from_config(cfg, component="text")
    width = metadata["hidden_size"]
    report["phase"] = "reference_projections"
    batches = []
    for layer in ((0, 1, 47) if transformer else (0, 1)):
        local = metadata["hybrid_layer_pattern"][layer] == 1
        pre = "swa_" if local else ""
        q_heads = metadata[pre + "num_attention_heads"]
        kv_heads = metadata[pre + "num_key_value_heads"]
        head = metadata[pre + "head_dim"]
        value = metadata[pre + "v_head_dim"]
        rotary = int(head * metadata["partial_rotary_factor"]) & ~1
        theta = metadata[pre + "rope_theta"]
        g = torch.Generator().manual_seed(1378 + layer)
        x = (torch.randn((TOKENS, width), generator=g) * 0.5).contiguous()
        block = next(m for m in model.modules if m.key == f"model.layers.{layer}")
        attn = block.attn
        if transformer:
            block.attn_norm.load(device)
            residual = x.to(device)
            attn_x = block.attn_norm.forward(residual, {}, out_dtype=torch.half)
            block.attn_norm.unload()
        else:
            x = x.half()
            attn_x = x.to(device)
        projections = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj)
        for projection in projections:
            projection.load(device)
        # Packed output weights already include the checkpoint's value scale.
        q, k, v = (p.forward(attn_x, {}, torch.half) for p in projections[:3])
        pos = torch.arange(TOKENS, device=device)
        freq = pos[:, None] * theta ** (-torch.arange(0, rotary, 2, device=device).float() / rotary)
        sn, cs = freq.sin()[:, None, :], freq.cos()[:, None, :]

        def rotate(rows, heads):
            rows = rows.reshape(TOKENS, heads, head)
            a, b = rows[..., :rotary].float().chunk(2, -1)
            return torch.cat((a * cs - b * sn, b * cs + a * sn, rows[..., rotary:]), -1).half()

        ratio = q_heads // kv_heads
        q = rotate(q, q_heads).transpose(0, 1).float()
        k = rotate(k, kv_heads).repeat_interleave(ratio, 1).permute(1, 2, 0).float()
        v = (v.reshape(TOKENS, kv_heads, -1)[..., :value]
             .repeat_interleave(ratio, 1).transpose(0, 1).float())
        span = pos[:, None] - pos[None, :]
        invalid = (span < 0) | ((span >= metadata["sliding_window"]) if local else False)
        scores = (q @ k / math.sqrt(head)).masked_fill_(invalid, -torch.inf)
        if metadata["add_swa_attention_sink_bias" if local else "add_full_attention_sink_bias"]:
            sinks = cfg.stc.get_tensor(f"{attn.key}.attention_sink_bias", device, no_defer=True)
            scores = torch.cat((scores, sinks.float().view(q_heads, 1, 1)
                                .expand(q_heads, TOKENS, 1)), -1)
        readout = (scores.softmax(-1)[..., :TOKENS] @ v).transpose(0, 1)
        y = projections[3].forward(readout.reshape(TOKENS, q_heads * value).half().contiguous(),
                                   {}, torch.float32)
        for projection in projections:
            projection.unload()
        if transformer:
            report["phase"] = f"reference_mlp_{layer}"
            block.mlp_norm.load(device)
            residual = residual + y
            normalized = block.mlp_norm.forward(residual, {}, out_dtype=torch.half)
            block.mlp_norm.unload()
            block.mlp.load(device)
            y = residual + block.mlp.forward(normalized, {}, out_dtype=torch.float32)
            block.mlp.unload()
        batches.extend((x.numpy().astype("<f4" if transformer else "<f2").tobytes(),
                        y.cpu().numpy().astype("<f4").tobytes()))
    return b"".join(batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("receipt", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--packed-decode", action="store_true")
    mode.add_argument("--transformer", action="store_true")
    args = parser.parse_args()
    report = {"passed": False, "phase": "setup"}
    try:
        ids = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not ids.startswith("GPU-") or "," in ids:
            raise ValueError("one admitted CUDA UUID required")
        import torch
        with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
            fixture = reference(args.checkpoint, report, args.transformer)
        gc.collect()
        torch.cuda.empty_cache()
        report["phase"] = "native_transformer" if args.transformer else "native_attention"
        command = [args.native, args.checkpoint]
        if args.packed_decode:
            command.append("--packed-decode")
        proc = subprocess.run(command, input=fixture, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=180, check=False)
        report["exit_code"] = proc.returncode
        if proc.returncode == 0:
            report.update(json.loads(proc.stdout))
            report["passed"] = (
                len(report["cases"]) == (3 if args.transformer else 2)
                and all([c["rows"] for c in case["chunks"]] ==
                        ([256, 2, 1, 1] if args.packed_decode or args.transformer else [256, 2, 2])
                        and all(c["max_row_rms"] <= (0.03 if args.transformer else 0.02)
                                and (not args.transformer or
                                     (c["delta_rms"] <= 0.04 and c["routes_valid"]))
                                for c in case["chunks"])
                        for case in report["cases"])
            )
            report["phase"] = "done"
        else:
            error = proc.stderr.decode(errors="replace")
            report["codes"] = re.findall(r"CUDA_ERROR_[A-Z_]+|native status -?\d+", error)
            report["sites"] = [site for site in (
                "projection buffers", "buffer spans", "partial RoPE", "attention shape",
                "EXL3", "context", "non-finite", "device memory", "workspace", "routing",
            ) if site in error]
    except Exception as exc:
        report["error_type"] = type(exc).__name__
    args.receipt.write_text(json.dumps(report, indent=2) + "\n")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
