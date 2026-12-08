"""Verify Flash Next's native residual sites against the FP32 equations."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F


def difference(actual, expected):
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    delta = actual - expected
    return {
        "values": actual.numel(),
        "relative_rms": (delta.norm() / expected.norm()).item(),
        "max_absolute": delta.abs().max().item(),
    }


@torch.inference_mode()
def check(binary, model):
    cfg = json.loads((model / "config.json").read_text())["text_config"]
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    h, streams, eps = cfg["hidden_size"], cfg["hc_count"], cfg["rms_norm_eps"]
    torch.backends.cuda.matmul.allow_tf32 = False

    def weight(prefix, name):
        key = f"{prefix}.{name}.weight"
        with safe_open(model / index[key], framework="pt", device="cpu") as shard:
            return shard.get_tensor(key).to("cuda", dtype=torch.float32)

    def site(prefix, update):
        norm = weight(prefix, "hc_norm").reshape(streams, h) + 1
        down = weight(prefix, "input_mix_weight_down")
        up = weight(prefix, "input_mix_weight_up")
        inject = weight(prefix, "block_inject_weight") if update else None

        def reference(state):
            x = state * (state.square().mean(-1, keepdim=True) + eps).rsqrt() * norm
            flat = x.flatten(1)
            latent = F.silu(F.linear(flat, down) / streams)
            logits = F.linear(latent, up).reshape_as(x)
            mix = (logits.sigmoid() * x).mean(1)
            gate = None if inject is None else 2 * (F.linear(flat, inject) / streams).sigmoid()
            return mix, gate

        return reference

    attention = site("model.language_model.layers.0.attn_hyper_connection", True)
    final = site("model.language_model.hyper_connection_mixer", False)
    gen = torch.Generator().manual_seed(1661)
    rows = []
    for n in (1, 2, 17, 256):
        state = torch.randn(n, streams, h, generator=gen)
        residual = torch.randn(n, h, generator=gen) * 0.7
        state[:, 1].mul_(0.05)
        state[:, -1].mul_(5)
        run = subprocess.run(
            [binary, model, str(n)],
            input=state.numpy().tobytes() + residual.numpy().tobytes(),
            capture_output=True, check=False, timeout=180,
        )
        if run.returncode:
            return {"pass": False, "native_exit": run.returncode,
                    "sites": [x for x in ("CUDA", "stream", "gate", "mixer", "tensor", "residual")
                              if x.lower().encode() in run.stderr.lower()]}
        assert len(run.stdout) == 4 * n * h * (1 + streams)
        mix_bytes, state_bytes = 2 * n * h, 4 * n * streams * h
        mix = torch.from_numpy(np.frombuffer(run.stdout[:mix_bytes], dtype="<f2").copy())
        out = torch.from_numpy(np.frombuffer(
            run.stdout[mix_bytes:mix_bytes + state_bytes], dtype="<f4").copy())
        final_out = torch.from_numpy(np.frombuffer(run.stdout[mix_bytes + state_bytes:],
                                                 dtype="<f2").copy())
        state, residual = state.cuda(), residual.cuda()
        want, gate = attention(state)
        next_state = state + gate.unsqueeze(-1) * residual.unsqueeze(1)
        last, _ = final(next_state)
        checks = {
            "sublayer_input": difference(mix.cuda().float().reshape_as(want), want),
            "injected_state": difference(out.cuda().reshape_as(next_state), next_state),
            "final_mix": difference(final_out.cuda().float().reshape_as(last), last),
        }
        rows.append({"rows": n, **checks,
                     "pass": all(v["relative_rms"] <= 0.003 for v in checks.values())})
    return {"pass": all(v["pass"] for v in rows), "cases": rows}


if __name__ == "__main__":
    binary, model, output = map(Path, sys.argv[1:])
    try:
        result = check(binary, model)
    except (AssertionError, OSError, KeyError, RuntimeError, ValueError,
            subprocess.SubprocessError) as error:
        result = {"pass": False, "error_type": type(error).__name__}
    output.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(not result["pass"])
