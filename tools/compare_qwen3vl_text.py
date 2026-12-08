#!/usr/bin/env python3
"""Compare native Qwen3-VL conditioning with the installed model on synthetic inputs."""

import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import Qwen3VLForConditionalGeneration


def compare(binary, model):
    run = subprocess.run([binary, model], capture_output=True, timeout=300)
    if run.returncode:
        return dict(passed=False, native_exit=run.returncode,
                    sites=[s for s in ("Qwen3-VL", "RMSNorm", "cuBLAS", "CUDA")
                           if s.encode() in run.stderr])
    native = json.loads(run.stdout)
    started = time.monotonic()
    full = Qwen3VLForConditionalGeneration.from_pretrained(
        model, dtype=torch.bfloat16, local_files_only=True, device_map={"": "cuda"},
        attn_implementation="sdpa",
    ).eval()
    torch.cuda.synchronize()
    load_s = time.monotonic() - started
    text = full.model.language_model
    # Conditioning uses the representation before the final RMSNorm.
    hook = text.norm.register_forward_hook(lambda module, args, output: args[0])
    results = []
    try:
        for case in native["cases"]:
            rows = case["rows"]
            i = torch.arange(rows, device="cuda")
            ids = (31 + (i * 157) % 19200).unsqueeze(0)
            coords = torch.stack((i, (i * 7) % rows, i // 3) if case["spatial_rotary"]
                                 else (i, i, i)).unsqueeze(1)
            kwargs = {"input_ids": ids}
            mixed = case.get("visual_features", False)
            if mixed:
                indices = [4, 5, 19, 20]
                hidden = text.config.hidden_size
                columns = torch.arange(len(indices) * hidden, device="cuda")

                def features(seed):
                    return (((columns * 17 + seed * 7) % 31 - 15).float() / 512
                            ).bfloat16().view(len(indices), hidden)

                embeddings = text.embed_tokens(ids)
                embeddings[0, indices] = features(1)
                mask = torch.zeros_like(ids, dtype=torch.bool)
                mask[0, indices] = True
                kwargs = dict(inputs_embeds=embeddings, visual_pos_masks=mask,
                              deepstack_visual_embeds=[features(s) for s in (2, 3, 4)])
            started = time.monotonic()
            res = text(**kwargs, position_ids=coords, use_cache=False).last_hidden_state
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            want = res.cpu().double().view(rows, -1)
            got = torch.tensor(case["words"], dtype=torch.int32).short().view(torch.bfloat16)
            got = got.double().view_as(want)
            delta = (want - got).square().sum(dim=-1)
            norm = want.square().sum(dim=-1).clamp_min(1e-30)
            rms = (delta.sum() / norm.sum()).sqrt().item()
            worst = (delta / norm).sqrt().max().item()
            passed = rms <= 0.015 and worst <= 0.03 and case["repeat_exact"]
            results.append(dict(rows=rows, spatial_rotary=case["spatial_rotary"], visual_features=mixed,
                                relative_rms=rms, worst_row_relative_rms=worst,
                                bitwise_exact=int((want == got).sum()), values=got.numel(),
                                repeat_exact=case["repeat_exact"], passed=passed,
                                native_repeat_s=case["repeat_s"], reference_first_s=elapsed))
    finally:
        hook.remove()
    return dict(passed=all(r["passed"] for r in results), cases=results,
                native_layers=native["layers"], native_load_s=native["load_s"],
                reference_load_s=load_s)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    binary, model, path = map(Path, sys.argv[1:4])
    try:
        with torch.inference_mode():
            result = compare(binary, model)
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
