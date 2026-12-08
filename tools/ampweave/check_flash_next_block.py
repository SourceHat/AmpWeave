"""Compare either complete decoder layer family against the installed reference."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


@torch.inference_mode()
def check(binary, model, layer):
    from exllamav3.model.config import Config
    from exllamav3.architecture.qwen4_exp import Qwen4ExpModel
    from exllamav3.modules import TransformerBlock
    from exllamav3.modules.attn import prepare_for_attn

    cfg = Config.from_directory(str(model))
    stack = Qwen4ExpModel(cfg)
    block = next(m for m in stack.modules if isinstance(m, TransformerBlock) and m.layer_idx == layer)
    rows = 51
    gen = torch.Generator().manual_seed(671)
    x = torch.randn((1, rows, cfg.hc_mult, cfg.hidden_size), generator=gen)
    x[:, ::7] *= 0.25
    p = subprocess.run([binary, model, str(layer)], input=x.numpy().tobytes(),
                       capture_output=True, timeout=450, check=False)
    if p.returncode:
        return {"pass": False, "exit_code": p.returncode,
                "sites": [s for s in ("CUDA", "sparse", "append", "projection", "layer", "layout",
                                      "weight", "missing field", "history")
                          if s.lower().encode() in p.stderr.lower()]}
    assert len(p.stdout) == 2 * x.numel() * 4
    whole, chunked = torch.from_numpy(np.frombuffer(p.stdout, dtype="<f4").copy()).reshape(2, *x.shape)
    block.load(torch.device("cuda:0"))
    params = {"attn_mode": "flash_attn_nc"}
    prepare_for_attn(torch.zeros((1, rows), dtype=torch.long, device="cuda"), params)
    want = block.forward(x.cuda().clone(), params).float().cpu()

    def error(a, b):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        return (a - b).norm().item() / max(b.norm().item(), 1e-20)

    ref_error = error(whole - x, want - x)
    chunk_error = error(chunked - x, whole - x)
    return {"pass": ref_error <= 0.03 and chunk_error <= 0.03, "rows": rows, "layer": layer,
            "compared_values": x.numel(), "reference_update_relative_rms": ref_error,
            "chunked_update_relative_rms": chunk_error,
            "reference_full_relative_rms": error(whole, want)}


if __name__ == "__main__":
    binary, model, output, layer = sys.argv[1:]
    try:
        result = check(Path(binary), Path(model), int(layer))
    except (AssertionError, OSError, RuntimeError, ValueError, KeyError, AttributeError,
            subprocess.SubprocessError, TypeError) as error:
        result = {"pass": False, "error_type": type(error).__name__,
                  "locations": [t.name for t in __import__("traceback").extract_tb(error.__traceback__)[-4:]]}
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(not result["pass"])
