"""Reduce routed calibration captures to AmpWeave activation moments on the CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(capture, config, output, layer=None, threads=4):
    receipt = json.loads(capture.read_text())
    if receipt["status"] != "complete":
        raise ValueError("A complete reference capture is required")
    text = json.loads(config.read_text())["text_config"]
    loop = text["loop_config"]
    experts, hidden = text["n_routed_experts"], text["hidden_size"]
    layers = list(range(text["num_hidden_layers"])) if layer is None else [layer]
    if not all(0 <= i < text["num_hidden_layers"] for i in layers):
        raise ValueError("Requested layer is outside the model")
    visits = {i: loop["num_passes"] if loop["core_start"] <= i < loop["core_end"] else 1 for i in layers}
    output.mkdir(exist_ok=False)
    torch.set_num_threads(threads)
    result = {f"layer{i}.moments": torch.zeros((experts, hidden), dtype=torch.float64) for i in layers}
    chunks = {}
    for _, info in sorted(receipt["chunks"].items(), key=lambda p: int(p[0])):
        name = Path(info["file"])
        if name.name != str(name):
            raise ValueError("Invalid calibration chunk name")
        path = capture.parent / name
        if path.stat().st_size != info["bytes"]:
            raise ValueError(f"Calibration chunk size changed: {name}")
        chunks[name.name] = digest(path)
        with safe_open(path, framework="pt", device="cpu") as shard:
            for i in layers:
                prefix = f"layer{i}"
                x = shard.get_tensor(prefix + ".input").double().reshape(-1, hidden)
                ids = shard.get_tensor(prefix + ".indices").long().reshape(len(x), -1)
                weight = shard.get_tensor(prefix + ".route_weights").double().reshape_as(ids)
                expected = receipt["identity"]["sequence_tokens"] * receipt["identity"]["sequences_per_chunk"] * visits[i]
                if len(x) != expected or ids.shape != (len(x), text["num_experts_per_tok"]):
                    raise ValueError(f"Capture does not cover all visits of {prefix}")
                if not x.isfinite().all() or not weight.isfinite().all() or ids.min() < 0 or ids.max() >= experts:
                    raise ValueError(f"Invalid routed inputs in {prefix}")
                routed = torch.zeros((len(x), experts), dtype=torch.float64)
                routed.scatter_add_(1, ids, weight.square())
                result[prefix + ".moments"].addmm_(routed.T, x.square())
    dest = output / "model.safetensors"
    save_file({name: value.float() for name, value in sorted(result.items())}, dest)
    meta = {"format": "ampweave-routed-moments-v1", "sha256": digest(dest),
            "capture_sha256": digest(capture), "capture_identity": receipt["identity"],
            "chunks": chunks, "visits": visits}
    (output / "calibration.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "config", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--layer", type=int)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    prepare(args.capture, args.config, args.out, args.layer, args.threads)
