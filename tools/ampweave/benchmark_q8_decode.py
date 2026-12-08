"""Compare single-row Inkling Q8 decode variants on the same packed cache."""

import argparse
import ctypes as c
import json
import os
from pathlib import Path
import sys

import torch

from benchmark_experts import time_pair
from benchmark_q8 import Cache, Shape, attention_entry


def decode_splits(length, sm_count, kv_heads):
    def power2(n):
        return 1 << (n - 1).bit_length()

    def groups(n):
        return (length + n - 1) // n

    if length < 128:
        return 1
    occupancy = min(16, power2((sm_count + kv_heads - 1) // kv_heads))
    long = min(256, power2(groups(4096)))
    return min(max(occupancy, long), power2(groups(32)))


def compare(args):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible or torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one admitted GPU UUID")
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor) != (8, 0):
        raise ValueError("The paired experiment requires SM80")
    torch.cuda.set_per_process_memory_fraction(min(1.0, (6 << 30) / device.total_memory))
    control = attention_entry(c.CDLL(str(args.control)))
    candidate = attention_entry(c.CDLL(str(args.candidate)))
    generator = torch.Generator(device="cuda").manual_seed(3861)
    q_heads, kv_heads, extent, width = 24, 8, 1024, 128
    cases = (
        (0, 1, 0, False),
        (127, 1, 0, False),
        (2031, 1, 0, True),
        (32759, 1, 0, True),
        (131071, 1, 0, True),
        (474966, 1, 0, True),
        (1300, 1, 1024, False),
        (2031, 2, 0, False),
        (255, 47, 0, False),
    )
    receipt = {"sm_count": device.multi_processor_count, "cases": []}

    def normal(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)

    def alloc_rows(rows):
        shape = (rows, kv_heads)
        data = [torch.randint(-127, 128, (*shape, width), device="cuda",
                              dtype=torch.int8, generator=generator) for _ in range(2)]
        scales = [torch.rand((*shape, width // 32), device="cuda",
                             dtype=torch.float16, generator=generator) * .02 + .001
                  for _ in range(2)]
        storage = data + scales
        return storage, Cache(*(t.data_ptr() for t in storage))

    for base, rows, window, timed in cases:
        page_count = (base + rows + 255) // 256
        pages = torch.randperm(page_count, dtype=torch.int32, device="cuda", generator=generator)
        old_storage, old = alloc_rows(window or page_count * 256)
        pending_storage, pending = alloc_rows(rows)
        query = normal(rows, q_heads, width)
        relative = normal(rows, q_heads, extent)
        sink = normal(rows, q_heads)
        position = torch.tensor([base], dtype=torch.int32, device="cuda")
        split = decode_splits(min(base + 1, window) if window else base + 1,
                              device.multi_processor_count, kv_heads) if rows == 1 else 1
        shape = Shape(rows, q_heads, kv_heads, base, window, extent, split, None)

        def make_output():
            part = torch.empty((split, rows, q_heads, width), device="cuda", dtype=torch.float32)
            peaks = torch.empty_like(part[..., 0], memory_format=torch.contiguous_format)
            return torch.empty_like(query), part, peaks, torch.empty_like(peaks)

        ref, actual = make_output(), make_output()

        def run(op, output):
            status = op(
                torch.cuda.current_stream().cuda_stream,
                query.data_ptr(), relative.data_ptr(), sink.data_ptr(),
                c.byref(old), c.byref(pending), pages.data_ptr(),
                *(value.data_ptr() for value in output), c.byref(shape),
            )
            if status:
                raise RuntimeError(f"attention launch returned {status} at {base}/{rows}")
            return output[0]

        def assert_equal():
            if not torch.isfinite(actual[0]).all():
                raise ValueError(f"non-finite attention at {base}/{rows}")
            for a, b in zip(actual if split > 1 else actual[:1], ref):
                words = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
                if not torch.equal(a.view(words), b.view(words)):
                    raise ValueError(f"bit mismatch at {base}/{rows}, {split} splits")

        baseline = lambda: run(control, ref)
        trial = lambda: run(candidate, actual)
        baseline()
        trial()
        assert_equal()
        # Replay uses a changing device position while the launch arguments stay fixed.
        if rows == 1 and base:
            shape.base, shape.position = 0, position.data_ptr()
            position.fill_(base - 1)
            baseline()
            trial()
            assert_equal()
            position.fill_(base)
        timing = time_pair(baseline, trial, 24 if base >= 131071 else 100) if timed else None
        if timed:
            assert_equal()
        receipt["cases"].append(
            dict(position=base, rows=rows, window=window, splits=split, exact=True, timing=timing)
        )
        # Keep the ctypes pointer owners alive until both launches finish.
        del old_storage, pending_storage
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("control", "candidate", "out"):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("use a fresh numeric receipt path")
    try:
        with torch.inference_mode():
            report = {"passed": True, **compare(args)}
    except Exception as exc:
        report = {"passed": False, "error": type(exc).__name__, "message": str(exc)[:240]}
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    sys.exit(0 if report["passed"] else 1)
