"""Compare real Flash Next PLE weights and restored convolution state."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F


@torch.inference_mode()
def check(binary, model):
    cfg = json.loads((model / "config.json").read_text())["text_config"]
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    h, streams, eps = cfg["hidden_size"], cfg["hc_count"], cfg["rms_norm_eps"]
    dims = h * streams
    n, restored_rows = 51, 20
    torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.Generator().manual_seed(3625)
    state = torch.randn((n, streams, h), generator=g)
    state[::5].mul_(0.04)
    state[:, 2].mul_(3)
    run = subprocess.run(
        [binary, model], input=state.numpy().tobytes(),
        capture_output=True, check=False, timeout=240,
    )
    if run.returncode:
        return {"pass": False, "native_exit": run.returncode,
                "sites": [x for x in ("CUDA", "archive", "shape", "PLE", "tensor", "embedding")
                          if x.lower().encode() in run.stderr.lower()]}
    embed_bytes = n * cfg["ple_embed_dim"] * 2
    assert len(run.stdout) == embed_bytes + 4 * dims * (2 * n + restored_rows) + 4
    rewind_exact = bool(np.frombuffer(run.stdout[-4:], dtype="<u4")[0] == 1)
    embed = torch.from_numpy(np.frombuffer(run.stdout[:embed_bytes], dtype="<f2").copy())
    embed = embed.reshape(n, -1).cuda()
    arrays = np.frombuffer(run.stdout[embed_bytes:-4], dtype="<f4").copy().reshape(-1, streams, h)
    whole, split, restored = np.split(arrays, [n, 2 * n])
    prefix = f"model.language_model.layers.{cfg['ple_layer_ids'][0] - 1}.ple"

    def weight(name):
        key = f"{prefix}.{name}.weight"
        with safe_open(model / index[key], framework="pt", device="cpu") as shard:
            return shard.get_tensor(key).cuda()

    def norm(x, name):
        return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * (
            1 + weight(name).reshape(streams, h).float()
        )

    state = state.cuda()
    key = F.linear(embed, weight("key_proj")).reshape_as(state).float()
    val = F.linear(embed, weight("value_proj")).float()
    dot = (norm(state, "norm_query") * norm(key, "norm_key")).sum(-1) / (h ** 0.5)
    gated = (dot.sign() * dot.abs().sqrt()).sigmoid().unsqueeze(-1) * val.unsqueeze(1)
    conv = norm(gated, "norm_conv").half().reshape(n, dims)
    dilation = cfg["ngram_size"]
    pad = (cfg["ple_conv_kernel_size"] - 1) * dilation
    conv = F.conv1d(F.pad(conv.T.unsqueeze(0), (pad, 0)), weight("conv1d"),
                    groups=dims, dilation=dilation)
    delta = gated + F.silu(conv).reshape(dims, n).T.reshape_as(state).float()
    want = (state + delta).cpu().numpy()
    assert all(np.isfinite(x).all() for x in (whole, split, want))
    relative = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    exact = bool(np.array_equal(restored, split[-restored_rows:]))
    rms, split_rms = relative(whole, want), relative(split, whole)
    return {"pass": rms <= 0.003 and split_rms <= 0.001 and exact and rewind_exact,
            "rows": n, "restored_rows": restored_rows, "compared_values": whole.size,
            "relative_rms": rms, "split_relative_rms": split_rms,
            "restored_exact": exact, "rewind_exact": rewind_exact}


if __name__ == "__main__":
    binary, model, out = map(Path, sys.argv[1:])
    try:
        result = check(binary, model)
    except (AssertionError, OSError, KeyError, RuntimeError, ValueError,
            subprocess.SubprocessError) as error:
        result = {"pass": False, "error_type": type(error).__name__}
    out.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(not result["pass"])
