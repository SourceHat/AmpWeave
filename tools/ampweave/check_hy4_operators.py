"""Compare HY4 hyperconnections and E4M3 decoding with the checkpoint equations."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from check_hy4_engram import decode, header, read


ROWS, WIDTH = 9, 96


def bf16(x):
    v = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((v + 0x7FFF + ((v >> 16) & 1)) & 0xFFFF0000).view(np.float32)


def check(binary, fixed):
    cfg = read(fixed / "config.json")["text_config"]
    index = read(fixed / "model.safetensors.index.json")["weight_map"]
    h, k = cfg["hidden_size"], cfg["hc_mult"]
    expected = (ROWS * h * (3 + 2 * k) + ROWS * WIDTH) * 2
    child = subprocess.run([binary, fixed], capture_output=True, timeout=180)
    if child.returncode:
        return {"pass": False, "exit_code": child.returncode,
                "sites": [s for s in ("CUDA", "device", "mix", "Engram", "tensor")
                          if s.lower().encode() in child.stderr.lower()]}
    assert len(child.stdout) == expected
    words = np.frombuffer(child.stdout, dtype="<u2")
    start = 0

    def pop(shape):
        nonlocal start
        n = int(np.prod(shape))
        block = words[start:start + n].reshape(shape)
        start += n
        return (block.astype(np.uint32) << 16).view(np.float32)

    def weight(name):
        with (fixed / index[name]).open("rb") as f:
            meta, offset = header(f)
            t = meta[name]
            a, b = t["data_offsets"]
            assert t["dtype"] == "F32"
            f.seek(offset + a)
            return np.frombuffer(f.read(b - a), dtype="<f4").reshape(t["shape"])

    def sample(shape, seed):
        return (((np.arange(np.prod(shape), dtype=np.int64) * 53 + seed) % 257 - 128)
                .astype(np.float32).reshape(shape) / 64)

    def rms(x, y):
        assert np.isfinite(x).all() and np.isfinite(y).all()
        return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-20))

    state = sample((ROWS, k, h), 71)
    delta = sample((ROWS, h), 113)
    flat = state.reshape(ROWS, -1)
    norm = np.sqrt(np.square(flat).mean(axis=1, keepdims=True) + cfg["rms_norm_eps"])
    results = []
    for site, prefix, write in [
        ("attention", "model.layers.0.hc_attn_layer.hc_pre.hc_", True),
        ("moe", "model.layers.1.hc_mlp_layer.hc_pre.hc_", True),
        ("head", "model.hc_head.hc_head_", False),
    ]:
        logits = flat @ weight(prefix + "fn").T / norm
        z = logits * np.repeat(weight(prefix + "scale"), k) + weight(prefix + "base")
        gates = 1 / (1 + np.exp(-z))
        mix = bf16(((gates[:, :k] + cfg["hc_eps"])[..., None] * state).sum(axis=1))
        row = {"site": site, "mixed_rms": rms(pop(mix.shape), mix), "chunk_shape_exact": True}
        if write:
            gain = gates[:, k:] * cfg["hc_magnitude"] + cfg["hc_eps"]
            want = bf16(state + gain[..., None] * delta[:, None, :])
            row["injected_rms"] = rms(pop(want.shape), want)
        results.append(row)

    packed = bytearray()
    for r in range(ROWS):
        packed.extend(((r * 11 + i * 7) % 127) | (128 if (i + r) % 2 == 0 else 0) for i in range(WIDTH))
        scale = bf16([(r + 1) / 512]).view(np.uint32)[0] >> 16
        packed.extend(int(scale).to_bytes(2, "little"))
    got = words[start:].astype("<u2", copy=False).tobytes()
    exact = got == decode(packed, WIDTH + 2)
    return {"pass": exact and all(max(r["mixed_rms"], r.get("injected_rms", 0)) <= 0.003 for r in results),
            "engram_bitwise": exact, "engram_values": ROWS * WIDTH, "mixers": results}


if __name__ == "__main__":
    binary, fixed, out = map(Path, sys.argv[1:])
    try:
        report = check(binary, fixed)
    except (ValueError, KeyError, OSError, AssertionError, subprocess.SubprocessError) as e:
        report = {"pass": False, "error_type": type(e).__name__}
    out.write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(not report["pass"])
