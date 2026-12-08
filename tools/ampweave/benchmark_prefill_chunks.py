"""Measure Q8 global prefill chunk sizes on the same 1,024 query rows."""

import argparse
import ctypes as c
import json
from pathlib import Path

import torch

from benchmark_experts import error, time_pair
from benchmark_q8 import Cache, Shape, attention_entry


PAGE, HEAD, Q_HEADS, KV_HEADS, EXTENT = 256, 128, 24, 8, 1024
TOTAL = 1024
CHUNKS = (256, 512, 1024)
BASES = (32759, 131071, 474113)


def raw_cache(buffers):
    return Cache(*(buffer.data_ptr() for buffer in buffers))


def case(attention, commit, base):
    end = base + TOTAL
    pages = torch.arange((end + PAGE - 1) // PAGE - 1, -1, -1, dtype=torch.int32, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(170 + base)

    def rows(n):
        words = (n, KV_HEADS, HEAD)
        scales = (n, KV_HEADS, HEAD // 32)
        values = tuple(
            torch.randint(-127, 128, words, device="cuda", generator=gen, dtype=torch.int8)
            for _ in range(2)
        )
        return values + tuple(
            torch.rand(scales, device="cuda", generator=gen, dtype=torch.float16) * .02 for _ in range(2)
        )

    def normal(*shape):
        return torch.randn(shape, device="cuda", generator=gen, dtype=torch.bfloat16)

    old_buffers = rows(len(pages) * PAGE)
    pending_buffers = rows(TOTAL)
    old = raw_cache(old_buffers)
    query = normal(TOTAL, Q_HEADS, HEAD)
    relative = normal(TOTAL, Q_HEADS, EXTENT)
    sink = normal(TOTAL, Q_HEADS)
    positions = torch.arange(base, end, device="cuda", dtype=torch.long)
    dest = pages[positions // PAGE].long() * PAGE + positions % PAGE

    def variant(chunk):
        out = torch.empty_like(query)
        blocks = [
            (Shape(chunk, Q_HEADS, KV_HEADS, base + i, 0, EXTENT, 1, None),
             raw_cache([tensor[i:i + chunk] for tensor in pending_buffers]),
             query[i:].data_ptr(), relative[i:].data_ptr(), sink[i:].data_ptr(), out[i:].data_ptr())
            for i in range(0, TOTAL, chunk)
        ]

        def run():
            stream = torch.cuda.current_stream().cuda_stream
            for shape, pending, q, r, s, o in blocks:
                rc = attention(stream, q, r, s, c.byref(old), c.byref(pending),
                               pages.data_ptr(), o, None, None, None, c.byref(shape))
                if rc:
                    raise RuntimeError(f"attention launch error {rc}")
                rc = commit(stream, c.byref(old), c.byref(pending), pages.data_ptr(),
                            shape.rows, KV_HEADS, shape.base, 0, None)
                if rc:
                    raise RuntimeError(f"commit launch error {rc}")
            return out

        return run

    variants = {chunk: variant(chunk) for chunk in CHUNKS}
    outputs = {}
    for chunk, run in variants.items():
        # Every arm must fill its own new pages, regardless of prior calls.
        for buffer in old_buffers:
            buffer[dest] = 0
        output = run()
        if not torch.isfinite(output).all().item():
            raise ValueError("non-finite attention output")
        if not all(torch.equal(got[dest], expected)
                   for got, expected in zip(old_buffers, pending_buffers, strict=True)):
            raise ValueError("Q8 commit mismatch")
        outputs[chunk] = output

    reference = outputs[CHUNKS[0]]
    report = {"position": base, "rows": TOTAL, "reference_chunk": CHUNKS[0], "variants": []}
    for chunk in CHUNKS[1:]:
        output = outputs[chunk]
        exact = torch.equal(output.view(torch.int16), reference.view(torch.int16))
        result = {"chunk": chunk, "exact": exact, "relative_l2": error(output, reference)}
        result["timing"] = time_pair(variants[CHUNKS[0]], variants[chunk], 1) if exact else None
        report["variants"].append(result)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {"passed": False, "cases": []}
    with args.out.open("x") as stream:
        try:
            if torch.cuda.device_count() != 1:
                raise ValueError("expose exactly one admitted CUDA device")
            budget = 6 << 30
            device = torch.cuda.get_device_properties(0)
            torch.cuda.set_per_process_memory_fraction(budget / device.total_memory)
            report.update(architecture=[device.major, device.minor],
                          multiprocessors=device.multi_processor_count)
            library = c.CDLL(str(args.library))
            attention = attention_entry(library)
            commit = library.ampweave_inkling_q8_commit
            commit.argtypes = [c.c_void_p] + [c.POINTER(Cache)] * 2 + [c.c_void_p] + [c.c_int] * 4 + [c.c_void_p]
            with torch.inference_mode():
                for base in BASES:
                    report["cases"].append(case(attention, commit, base))
            report["passed"] = all(v["exact"] for row in report["cases"] for v in row["variants"])
        except Exception as exc:
            report["error"] = type(exc).__name__
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
