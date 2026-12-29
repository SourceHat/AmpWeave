"""Compare a B6 block with the pinned Python implementation without saving activations."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from safetensors import safe_open


def unpack(data):
    data = torch.tensor(data, dtype=torch.uint8, device="cuda").reshape(-1, 672)
    scale = data[:, 512:544].contiguous().view(torch.float16).float()
    group = (data[:, :512].float().reshape(-1, 16, 32) - 127.5) * (scale / 128)[..., None]
    h = torch.tensor([[(-1.0) ** ((a & b).bit_count() % 2) / 32 ** 0.5
                       for b in range(32)] for a in range(32)], device="cuda")
    latent = (group @ h).flatten(1).to(torch.float16).bfloat16()
    rope = data[:, 544:].contiguous().view(torch.bfloat16).reshape(-1, 32, 2)
    return torch.cat((latent, rope.transpose(1, 2).reshape(-1, 64)), dim=-1)


def compare(args, payload):
    from hy4_dfly_b6 import Correction, DraftAttention, DraftExperts, Weights, rms

    width = 3072
    rows = sum(map(len, payload["positions"]))
    def input_rows(rows, seed):
        i = torch.arange(rows * width, dtype=torch.int64, device="cuda")
        return (((i * 73 + (i // 11) * 37 + seed * 113) % 521 - 260) / 256
                ).bfloat16().reshape(rows, width)

    source = input_rows(rows, 2)
    attention, output = (torch.tensor(payload[k], dtype=torch.uint16, device="cuda")
                         .view(torch.bfloat16).reshape_as(source)
                         for k in ("attention", "output"))
    target_pages = unpack(payload["packed"])
    with safe_open(args.draft / "model.safetensors", framework="pt", device="cpu") as weights:
        loaded = Weights(weights)
        device = torch.device("cuda:0")
        block = DraftAttention(loaded, "model.layers.0.", device)
        moe = DraftExperts(loaded, "model.layers.0.", device)
        correction = Correction(loaded, device)

    def relative(got, expected):
        x, y = got.float(), expected.float()
        return float((x - y).norm() / y.norm().clamp_min(1e-12))

    report = []
    corr = []
    start = 0
    for lane, (positions, picks) in enumerate(zip(payload["positions"], payload["picked"], strict=True)):
        n = len(positions)
        ids = torch.tensor([0 if x is None else x for x in picks], device="cuda")
        valid = torch.tensor([[x is not None for x in picks]], device="cuda")
        expected = block(source[None, start:start+n], target_pages[ids][None], valid,
                         torch.tensor([[v[0] for v in positions]], device="cuda"))[0]
        draft_attn = attention[start:start+n]
        draft_mlp = output[start:start+n]
        expected_mlp = expected + moe(rms(expected, block.n2))
        replay_mlp = draft_attn + moe(rms(draft_attn, block.n2))
        report.append(dict(
            rows=n, cached_rows=int(valid.sum()),
            attention_rms=relative(draft_attn, expected),
            mlp_only_rms=relative(draft_mlp, replay_mlp),
            block_rms=relative(draft_mlp, expected_mlp),
            finite=all(bool(x.isfinite().all()) for x in
                       (expected, expected_mlp, draft_attn, draft_mlp)),
        ))
        start += n
        private = []
        for step, words in enumerate(payload["correction"]):
            h = input_rows(len(payload["positions"]), 9 + step)[lane:lane+1, None]
            previous = input_rows(len(payload["positions"]), 17 + step)[lane:lane+1, None]
            pos = torch.tensor([[positions[step][0]]], device="cuda")
            features = correction.features(h, previous)
            private.append(correction.new_key(features, pos))
            ref = (h if step == 0 else correction.step(h, features, pos, target_pages[ids][None],
                   valid, torch.cat(private, dim=1), step))
            native = torch.tensor(words[lane * width:(lane+1) * width],
                                  dtype=torch.uint16, device="cuda").view(torch.bfloat16)
            corr.append(dict(lane=lane, slot=step, relative_rms=relative(native, ref),
                             finite=bool(ref.isfinite().all() and native.isfinite().all())))
    invariants = {k: bool(payload[k]) for k in
                  ("repeat_exact", "causal_and_batch_isolation", "correction_repeat_exact",
                   "target_cache_exact")}
    return dict(passed=all(invariants.values()) and all(
        r["finite"] and r["attention_rms"] <= 0.006 and r["mlp_only_rms"] <= 0.006
        and r["block_rms"] <= 0.01 for r in report) and all(
        r["finite"] and r["relative_rms"] <= 0.01 for r in corr),
        checks=invariants, measurements=report, corrections=corr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "target", "draft", "reference", "report"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    start = time.monotonic()
    try:
        uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        job = os.environ.get("AMPWEAVE_JOB_ID", os.environ.get("MESHIFY_JOB_ID", "")).strip()
        if not (job and uuid.startswith("GPU-") and "," not in uuid):
            raise ValueError("expected one managed GPU")
        proc = subprocess.run([args.binary, args.target, args.draft], capture_output=True,
                              check=False, timeout=180)
        if proc.returncode:
            result = dict(passed=False, native_exit=proc.returncode,
                          native_sites=[s for s in ("HY4", "CUDA", "cuBLAS", "draft")
                                        if s.encode() in proc.stderr])
        else:
            sys.path.insert(0, str(args.reference))
            torch.set_num_threads(2)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            with torch.inference_mode():
                result = compare(args, json.loads(proc.stdout))
    except Exception as e:
        tb = e.__traceback__
        while tb.tb_next is not None:
            tb = tb.tb_next
        result = dict(passed=False, error_type=type(e).__name__, site=tb.tb_frame.f_code.co_name,
                      line=tb.tb_lineno)
    result["seconds"] = time.monotonic() - start
    with args.report.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
