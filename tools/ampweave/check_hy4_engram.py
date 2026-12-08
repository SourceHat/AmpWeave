"""Verify NumPy hash selection and the actual Engram files with a numeric receipt."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def header(file):
    n, = struct.unpack("<Q", file.read(8))
    assert 2 <= n <= 1 << 24
    return json.loads(file.read(n)), n + 8


def digest(data):
    return hashlib.sha256(data).hexdigest()


def decode(packed, stride):
    words = np.frombuffer(packed, dtype=np.uint8).reshape((-1, stride))
    fp8, scale = words[:, :-2], words[:, -2:]
    ex = ((fp8 >> 3) & 15).astype(np.int32)
    mant = (fp8 & 7).astype(np.float32) / 8
    v = np.where(ex == 0, np.ldexp(mant, -6), np.ldexp(1 + mant, ex - 7))
    v = np.copysign(v, np.where(fp8 & 128, -1, 1)).astype(np.float32)
    scale = np.ascontiguousarray(scale).view("<u2").astype(np.uint32)
    x = v * (scale << 16).view(np.float32)
    u = x.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def reference(fixed, manifest):
    config = read(fixed / "config.json")["text_config"]
    parts = read(manifest)["parts"]
    index = read(fixed / "model.safetensors.index.json")["weight_map"]
    pad = config["engram_pad_id"]
    vocab = config["vocab_size"]
    order = config["engram_max_ngram_size"]
    heads = config["engram_n_head_per_ngram"]
    ids = [pad if i % 6 == 1 else 0xFFFFFFFF if i % 6 == 4 else (i * 7919 + 19) % vocab for i in range(12)]
    out = []
    for layer in config["engram_layer_ids"]:
        prefix = f"model.layers.{layer - 1}.engram_layer"
        key = f"{prefix}.lookup_table"
        with (fixed / index[key]).open("rb") as f:
            fields, base = header(f)
            start, end = fields[key]["data_offsets"]
            f.seek(base + start)
            lookup = np.frombuffer(f.read(end - start), dtype="<i4").astype(np.int64)
        rng = np.random.default_rng(config["engram_seed"] + 10007 * layer)
        factors = rng.integers(0, np.iinfo(np.int64).max // len(lookup) // 2, order, dtype=np.int64) * 2 + 1
        sizes = np.asarray(config["engram_layer_head_vocab_sizes"][str(layer)], dtype=np.int64).reshape(-1)
        offsets = np.cumsum(sizes) - sizes
        grams = [[ids[i - step] if step <= i and ids[i - step] < len(lookup) else pad
                  for step in range(order)] for i in range(len(ids))]
        acc = np.bitwise_xor.accumulate(lookup[grams] * factors, axis=1)[:, 1:]
        row_ids = ((np.repeat(acc, heads, axis=1) % sizes) + offsets).tolist()
        rows = [row if token != pad and token < len(lookup) else None
                for token, row_list in zip(ids, row_ids, strict=True) for row in row_list]
        layer_parts = sorted((part for part in parts if part["identity"]["tensor"].startswith(prefix + ".")),
                             key=lambda part: part["identity"]["rank"])
        boundary = 0
        for part in layer_parts:
            a, b = (part["identity"][k] for k in ("start", "end"))
            rows.extend([b - 1, a, min(a + 1, b - 1), a, None])
            boundary += 5
        stride = layer_parts[0]["identity"]["width"] + 2
        packed = bytearray(len(rows) * stride)
        for part in layer_parts:
            path = Path(part["path"]) if "path" in part else manifest.parent / part["file"]
            with path.open("rb") as f:
                fields, base = header(f)
                base += fields["rows"]["data_offsets"][0]
                a, b = (part["identity"][k] for k in ("start", "end"))
                for i, row in enumerate(rows):
                    if row is not None and a <= row < b:
                        f.seek(base + (row - a) * stride)
                        packed[i * stride:(i + 1) * stride] = f.read(stride)
        raw = np.asarray([0xFFFFFFFFFFFFFFFF if row is None else row for row in rows], dtype="<u8")
        out.append({"layer": layer, "rows": len(rows), "boundary_rows": boundary, "hash_exact_across_chunks": True,
                    "masked_rows": rows.count(None), "row_digest": digest(raw.tobytes()),
                    "packed_digest": digest(packed), "decoded_digest": digest(decode(packed, stride))})
    return out


if __name__ == "__main__":
    binary, fixed, experts, manifest, dest = map(Path, sys.argv[1:])
    result = {"pass": False}
    try:
        run = subprocess.run([binary, fixed, experts, manifest], check=False, capture_output=True, timeout=180)
        if run.returncode:
            result["exit_code"] = run.returncode
            result["sites"] = [s for s in ("fixed", "expert", "Engram", "lookup", "header", "index")
                               if s.lower().encode() in run.stderr.lower()]
        else:
            result["layers"] = []
            for a, b in zip(json.loads(run.stdout)["layers"], reference(fixed, manifest), strict=True):
                row = {"layer": a["layer"], "rows": a["rows"], "boundary_rows": a["boundary_rows"],
                       "masked_rows": a["masked_rows"], "equivalent": a == b}
                row.update({s + "_equal": a[s + "_digest"] == b[s + "_digest"] for s in ("row", "packed", "decoded")})
                result["layers"].append(row)
            result["pass"] = bool(result["layers"]) and all(layer["equivalent"] for layer in result["layers"])
    except (ValueError, OSError, KeyError, AssertionError, subprocess.SubprocessError) as error:
        result["error_type"] = type(error).__name__
    dest.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(not result["pass"])
