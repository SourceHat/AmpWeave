"""Check AmpWeave's native tile decoder using Morrowmake's vectors_v2/e2e_256x512."""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

NATIVE = Path(__file__).resolve().parents[1] / "native"
WRAPPER = r"""
#include "fitq_decode.cuh"
#include <cstring>
extern "C" void unpack(const uint32_t *src, int words, uint8_t *dst) {
    for (int k = 0; k < 32; k++)
        for (int n = 0; n < 16; n++)
            for (int q = 0; q < 64; q++) {
                uint32_t v = fitq::quad(src + (k*16+n)*words, words, q);
                memcpy(dst + (n*16+q/4)*512+k*16+(q%4)*4, &v, 4);
            }
}
"""


def had(x):
    z = x.copy().reshape(-1, 128)
    for i in (1, 2, 4, 8, 16, 32, 64):
        pair = z.reshape(-1, 2, i)
        a, b = pair[:, 0].copy(), pair[:, 1].copy()
        pair[:, 0], pair[:, 1] = a + b, a - b
    return (z / np.sqrt(z.dtype.type(128))).reshape(x.shape)


def check(actual, expected):
    err = np.max(np.abs(actual - expected), axis=-1)
    bound = (2.0 ** -22) * np.max(np.abs(expected), axis=-1)
    if not np.all(err <= bound):
        raise ValueError(f"FITQ row tolerance exceeded: {err} > {bound}")


def probe_gpu(lib, packed, scales, sign_in, sign_out, unit, centre, ref, code):
    parts = [np.ascontiguousarray(p).view(np.uint32).ravel()
             for p in (packed, scales, sign_in, sign_out)]
    words = np.concatenate(parts)
    offsets = np.cumsum([0] + [p.size for p in parts[:-1]])
    entry = np.array([*offsets, packed.shape[-1], 0, 0], dtype=np.uint32)
    entry.view(np.float32)[5:] = [unit, centre]
    a8 = np.dtype([("q", "i1", (128,)), ("scale", "<f4"), ("sum", "<i4")])
    probe = lib.fitq_probe
    ptr, i = ctypes.c_void_p, ctypes.c_int
    probe.argtypes = [ptr, ctypes.c_size_t, ptr, ptr, i, i, i, ptr, ptr, ptr]
    probe.restype = i
    for rows, first, n in ((1, 0, 256), (4, 0, 256), (5, 128, 128),
                           (8, 0, 256), (9, 0, 256), (16, 128, 128),
                           (17, 0, 256), (31, 0, 256), (32, 0, 256)):
        indices = np.arange(rows) % 4
        x = np.ascontiguousarray(ref["X"][indices])
        act = np.empty((rows, 4), dtype=a8)
        rot = np.empty((rows, n), dtype=np.float32)
        out = np.empty_like(rot)
        rc = probe(words.ctypes.data, words.size, entry.ctypes.data, x.ctypes.data, rows,
                   first, n, act.ctypes.data, rot.ctypes.data, out.ctypes.data)
        if rc:
            raise RuntimeError(f"CUDA returned {rc} for {code}")
        np.testing.assert_array_equal(act["q"].reshape(rows, 512), ref["X_q"][indices])
        np.testing.assert_array_equal(act["sum"], ref["X_block_sum"][indices])
        np.testing.assert_allclose(act["scale"], ref["X_scale"][indices], rtol=1e-6, atol=1e-7)
        for got, key in ((rot, "y_rot_a8__"), (out, "y_a8__")):
            expected = ref[key + code][indices, first:first+n]
            # The kernel accumulates in FP32, the golden generator in FP64.
            err = np.abs(got - expected).max(axis=1)
            if not np.all(err <= 1e-6 * np.abs(expected).max(axis=1)):
                raise ValueError(f"{code} {rows} rows: {key} error {err}")
    full = np.ascontiguousarray(ref["X"][np.arange(10) % 4])
    bf = (full.view(np.uint32) >> 16).astype(np.uint16)
    expanded = (bf.astype(np.uint32) << 16).view(np.float32)
    act = np.empty((10, 4), dtype=a8)
    out, rot = (np.empty((10, 256), dtype=np.float32) for _ in range(2))
    rc = probe(words.ctypes.data, words.size, entry.ctypes.data, expanded.ctypes.data, 10,
               0, 256, act.ctypes.data, rot.ctypes.data, out.ctypes.data)
    fused = np.empty((5, 256), dtype=np.uint16)
    lib.fitq_groups_probe.argtypes = [ptr, ctypes.c_size_t, ptr, ptr, ptr]
    if rc or lib.fitq_groups_probe(words.ctypes.data, words.size, entry.ctypes.data,
                                   bf.ctypes.data, fused.ctypes.data):
        raise RuntimeError("CUDA grouped output probe failed")
    bits = np.concatenate((out[::2, :128], out[1::2, 128:]), axis=1).view(np.uint32)
    expected_bf = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    np.testing.assert_array_equal(fused, expected_bf, err_msg="grouped BF16 " + code)


def expert_case(gpu, samples, x):
    """Two mixed-code experts with alternating IDs and nonzero shared output."""
    arrays, entries, matrices = [], [], []
    for j, code in enumerate(("fq0p75", "fq2p5", "fq3", "fq6")):
        streams, scales, sin, sout, unit, centre, matrix = samples[code]
        width = streams.shape[-1]
        if j >= 2:
            # Reshape the first 256 input-major tiles as a 512 x 128 down matrix.
            streams = streams[:16].reshape(8, 32, width)
            tiles = matrix.reshape(16, 16, 32, 16).transpose(2, 0, 1, 3)
            matrix = tiles[:16].reshape(8, 32, 16, 16).transpose(1, 2, 0, 3).reshape(512, 128)
            scales, sin, sout = np.tile(scales, 2), sin[:4], np.tile(sout, 2)
        offsets = []
        for array in (streams, scales, sin, sout):
            offsets.append(sum(v.size for v in arrays))
            arrays.append(np.ascontiguousarray(array).view(np.uint32).ravel())
        entry = np.array([*offsets, width, 0, 0], dtype=np.uint32)
        entry.view(np.float32)[5:] = [unit, centre]
        entries.append(entry)
        matrices.append((matrix, sin, sout, scales, unit, centre))

    def project(a, idx):
        matrix, sin, sout, scales, unit, centre = matrices[idx]
        signs = lambda v: 1 - 2 * np.unpackbits(v.view(np.uint8), bitorder="little").astype(np.float32)
        z = had(a * signs(sin)).reshape(4, -1, 128)
        peak = np.maximum(np.abs(z).max(axis=-1), np.float32(1e-8))
        q = np.rint(z * (np.float32(127) / peak)[:, :, None]).clip(-127, 127)
        dot = np.einsum("mbk,nbk->mnb", q, matrix.reshape(len(scales), -1, 128).astype(np.float32) - centre)
        y = (dot * (peak / np.float32(127))[:, None, :]).sum(axis=-1) * np.float32(unit) * scales
        return had(y) * signs(sout)

    x = x.astype(np.float16)
    ids = np.array([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=np.int32)
    gains = np.array([[0.5, 0.25], [0.75, 0.5], [1, 0], [0.125, 1]], dtype=np.float32)
    shared = np.full(x.shape, 0.125, dtype=np.float32)
    expected = shared.copy()
    for idx in (0, 1):
        gate, up = np.split(project(x.astype(np.float32), idx), 2, axis=-1)
        gate = np.minimum(gate, 10)
        act = np.clip(up, -10, 10) * (gate / (1 + np.exp(-gate)))
        expected += project(act, 2 + idx) * np.where(ids == idx, gains, 0).sum(axis=1)[:, None]
    if not np.isfinite(expected).all() or np.all(expected == shared):
        raise ValueError("degenerate mixed-expert reference")
    if gpu:
        words, meta = np.concatenate(arrays), np.concatenate(entries)
        ptr = ctypes.c_void_p
        gpu.fitq_moe_probe.argtypes = [ptr, ctypes.c_size_t, ptr, ptr, ptr, ptr, ptr, ctypes.c_int]
        for n in (4, 8, 17, 256):
            take = np.arange(n) % len(x)
            xx, ii, gg, yy = x[take], ids[take], gains[take], shared[take]
            rc = gpu.fitq_moe_probe(words.ctypes.data, words.size, meta.ctypes.data, xx.ctypes.data,
                                    ii.ctypes.data, gg.ctypes.data, yy.ctypes.data, n)
            if rc:
                raise RuntimeError(f"CUDA MoE probe returned {rc}")
            np.testing.assert_allclose(yy, expected[take], atol=1e-4, rtol=1e-4)


def run(root, tmp, gpu):
    lib = tmp / "tile.so"
    subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared", "-x", "c++",
                    "-I", str(NATIVE), "-", "-o", str(lib)], input=WRAPPER, text=True, check=True)
    unpack = ctypes.CDLL(str(lib)).unpack
    unpack.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    unpack.restype = None
    raw = (root / "model.safetensors").read_bytes()
    start = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:start])
    records = json.loads((root / "fitq_manifest.json").read_text())["tensors"]
    spec = json.loads((root / "e2e_expected.json").read_text())

    def part(name):
        info = header[name]
        a, b = info["data_offsets"]
        dtype = {"U32": "<u4", "F32": "<f4"}[info["dtype"]]
        return np.frombuffer(raw[start+a:start+b], dtype=dtype).reshape(info["shape"])

    def signs(name):
        return 1.0 - np.unpackbits(part(name).view(np.uint8), bitorder="little") * np.float32(2)

    with np.load(root / spec["reference_npz"]) as ref:
        xr = had(ref["X"] * signs(records[spec["sign_in"]]["parts"]["bits"]))
        check(xr, ref["X_rot"])
        blocks = xr.reshape(4, 4, 128)
        peak = np.maximum(np.max(np.abs(blocks), axis=-1), np.float32(1e-8))
        a8 = np.rint(blocks * (np.float32(127) / peak)[:, :, None]).clip(-127, 127).astype(np.int32)
        scale = peak / np.float32(127)
        sums = a8.sum(axis=-1, dtype=np.int32)
        np.testing.assert_array_equal(a8.reshape(4, 512), ref["X_q"])
        np.testing.assert_array_equal(sums, ref["X_block_sum"])
        np.testing.assert_allclose(scale, ref["X_scale"], rtol=1e-6, atol=1e-7)
        samples = {}
        for code, meta in spec["codes"].items():
            r = records[meta["tensor"]]
            parts = r["parts"]
            packed = part(parts["streams"])
            data = np.empty((256, 512), dtype=np.uint8)
            unpack(packed.ctypes.data, packed.shape[-1], data.ctypes.data)
            w = data.reshape(256, 4, 128).astype(np.int32)
            dots = np.einsum("mbk,nbk->mnb", a8, w)
            np.testing.assert_array_equal(dots, ref["dot_u8__" + code], err_msg=code)
            centre = meta["centre"]
            if meta["signed_i8_xor"]:
                signed = (data ^ 128).view(np.int8).reshape(w.shape).astype(np.int32)
                dots = np.einsum("mbk,nbk->mnb", a8, signed)
                np.testing.assert_array_equal(dots, ref["dot_s8__" + code], err_msg=code)
                centre -= 128
            corrected = dots - centre * sums[:, None, :]
            acc = (corrected * scale[:, None, :]).sum(axis=-1)
            y = (acc * np.float32(r["unit"]) * part(parts["s_row"])).astype(np.float32)
            check(y, ref["y_rot_a8__" + code])
            check((had(y.astype(np.float64)) * signs(parts["out_signs"])).astype(np.float32),
                  ref["y_a8__" + code])
            if code in ("fq0p75", "fq2p5", "fq3", "fq6"):
                samples[code] = (packed, part(parts["s_row"]), part(records[r["sign_in"]]["parts"]["bits"]),
                                 part(parts["out_signs"]), r["unit"], meta["centre"], data)
            if gpu:
                probe_gpu(gpu, packed, part(parts["s_row"]), part(records[r["sign_in"]]["parts"]["bits"]),
                          part(parts["out_signs"]), r["unit"], meta["centre"], ref, code)
        expert_case(gpu, samples, ref["X"])
        print(f"{len(spec['codes'])} codes: native tile decode, A8, integer dots, and reference outputs passed")
        if gpu:
            print("CUDA single row, four-row tile, partial tile, grouped BF16 and mixed experts passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vectors", type=Path)
    parser.add_argument("--cuda-lib", type=Path, help="fitq_probe.cu shared library on an admitted GPU")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp_dir:
        run(args.vectors, Path(tmp_dir), ctypes.CDLL(str(args.cuda_lib.resolve())) if args.cuda_lib else None)
