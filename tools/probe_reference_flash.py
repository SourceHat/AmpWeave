"""Check inference-only FlashAttention against the installed Torch dispatch."""

import argparse
import ctypes as c
import json
import math
import os
from pathlib import Path
import statistics

import torch
from torch.nn.functional import scaled_dot_product_attention


def waves(call, repeats):
    values = []
    for _ in range(6):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            call()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / repeats)
    return dict(median_ms=statistics.median(values),
                mad_ms=statistics.median(abs(x - statistics.median(values)) for x in values))


def run(path):
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    job = os.environ.get("AMPWEAVE_JOB_ID", os.environ.get("MESHIFY_JOB_ID", "")).strip()
    if not (job and uuid.startswith("GPU-") and "," not in uuid):
        raise RuntimeError("expected one managed device")
    lib = c.CDLL(str(path))
    fn = lib.ampweave_reference_flash
    fn.argtypes = [c.c_void_p] * 6 + [c.c_int] * 7 + [c.c_float]
    fn.restype = c.c_int
    stream = torch.cuda.current_stream().cuda_stream
    g = torch.Generator(device="cuda").manual_seed(2187)
    numbers = {}
    for name, rows, keys, heads, kv_heads, width, stride, mode in [
        ("vision_72", 2048, 2048, 16, 16, 72, 72, "dense"),
        ("vision_72_padded", 2048, 2048, 16, 16, 72, 128, "dense"),
        ("text_36", 36, 36, 32, 8, 128, 128, "causal"),
        ("text_204", 204, 204, 32, 8, 128, 128, "causal"),
        ("image_1024", 4096, 4132, 32, 32, 128, 128, "dense"),
        ("edit_1024", 4096, 12356, 32, 32, 128, 128, "dense"),
        ("image_2048", 16384, 16420, 32, 32, 128, 128, "dense"),
        ("masked_edit_text", 32, 8256, 32, 32, 128, 128, "triangle"),
    ]:
        def t(n, h):
            return torch.randn((1, n, h, stride), device="cuda", dtype=torch.bfloat16,
                               generator=g)[..., :width]

        q, k, v = t(rows, heads), t(keys, kv_heads), t(keys, kv_heads)
        out = torch.empty((1, rows, heads, stride), device="cuda", dtype=torch.bfloat16)[..., :width]
        lse = torch.empty((heads, rows), device="cuda", dtype=torch.float32)
        mask = None
        if mode == "triangle":
            qi = torch.arange(rows, device="cuda")
            ki = torch.arange(keys, device="cuda")
            mask = (ki[None, :] <= qi[:, None] + keys - rows)[None, None]
        scale = 1.0 / math.sqrt(width)
        planes = tuple(p.transpose(1, 2) for p in (q, k, v))
        options = dict(attn_mask=mask, is_causal=mode == "causal", enable_gqa=heads != kv_heads,
                       scale=scale)

        def incumbent():
            return scaled_dot_product_attention(*planes, **options)

        def native():
            rc = fn(stream, q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
                    lse.data_ptr(), rows, keys, heads, kv_heads, width, stride, mode != "dense",
                    scale)
            if rc:
                raise RuntimeError(rc)

        ref = incumbent().transpose(1, 2)
        native()
        a, b = ref.float(), out.float()
        repeats = 3 if rows > 256 else 32
        numbers[name] = dict(
            rows=rows, keys=keys, heads=heads, kv_heads=kv_heads,
            logical_width=width, head_stride=stride, mode=mode,
            native_rms=float((a-b).norm() / a.norm().clamp_min(1e-20)),
            exact=bool(torch.equal(ref, out)),
            changed_values=int((ref != out).sum()), values=ref.numel(),
            reference=waves(incumbent, repeats), native=waves(native, repeats),
        )
    return dict(passed=all(r["exact"] for r in numbers.values() if r["mode"] != "triangle"),
                torch_version=torch.__version__, cases=numbers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            data = run(args.library)
    except Exception as error:
        loc = error.__traceback__
        while loc.tb_next is not None:
            loc = loc.tb_next
        data = dict(passed=False, error_type=type(error).__name__,
                    error_code=error.args[0] if error.args and isinstance(error.args[0], int) else None,
                    site=loc.tb_frame.f_code.co_name, line=loc.tb_lineno)
    with args.report.open("x") as dst:
        json.dump(data, dst, indent=2, allow_nan=False)
        dst.write("\n")
    raise SystemExit(not data["passed"])
