"""Compare the original Flash Next draft stack and its output mixer."""

import io
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch


@torch.inference_mode()
def check(binary, path, rotated=False, teach_probe=False):
    from exllamav3.architecture.qwen4_exp_mtp import Qwen4ExpMTPModel
    from exllamav3.model.config import Config
    from exllamav3.modules.attn import prepare_for_attn

    cfg = Config.from_directory(str(path))
    rows, streams, hidden = 17, cfg.hc_mult, cfg.hidden_size
    gen = torch.Generator().manual_seed(537)
    state = torch.randn(1, rows, streams, hidden, generator=gen, dtype=torch.half)
    embed = torch.randn(1, rows, hidden, generator=gen, dtype=torch.half) * 0.25
    args = ["--rotated-q8"] if rotated else []
    if teach_probe:
        args.append("--teach-probe")
    run = subprocess.run(
        [binary, path, "--observe", *args], input=state.numpy().tobytes() + embed.numpy().tobytes(),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300, check=False,
    )
    if run.returncode:
        return {"pass": False, "native_exit": run.returncode,
                "sites": [s for s in ("draft", "mixer", "index", "tensor", "layer", "CUDA")
                          if s.lower().encode() in run.stderr.lower()]}
    if teach_probe:
        result = json.loads(run.stdout)
        cases = result["cases"]
        passed = ([c["cache_only"] for c in cases] == [False, True, False]
                  and all(c["continuation_exact"] for c in cases))
        return {**result, "pass": passed, "rotated": rotated}
    payload = io.BytesIO(run.stdout)

    def frame(dtype, shape):
        n = int(np.prod(shape))
        data = payload.read(n * np.dtype(dtype).itemsize)
        assert len(data) == n * np.dtype(dtype).itemsize
        return torch.from_numpy(np.frombuffer(data, dtype=dtype).copy()).cuda().reshape(shape)

    d = (1, rows, hidden)
    q_heads, kv_heads, head_dim = cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
    q_shape, k_shape = (1, rows, q_heads, head_dim), (1, rows, kv_heads, head_dim)
    def attention_word(shape):
        dtype = torch.float16 if rotated else torch.bfloat16
        return frame("<i2", shape).view(dtype)

    native_input = frame("<f4", state.shape)
    attn_input = frame("<f2", d)
    qg = frame("<f2", (1, rows, q_heads, 2 * head_dim))
    q = attention_word(q_shape)
    k = attention_word(k_shape)
    v = attention_word(k_shape)
    attended = attention_word(q_shape)
    gated = frame("<f2", (1, rows, q_heads * head_dim))
    attn_update = frame("<f4", d)
    attn_state = frame("<f4", state.shape)
    expert_input = frame("<f2", d)
    picks = frame("<i4", (rows, cfg.num_experts_per_tok)).long()
    weights = frame("<f4", picks.shape)
    expert_update = frame("<f4", d)
    native_state = frame("<f4", state.shape)
    native_mix = frame("<f2", d)
    assert not payload.read(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    draft = Qwen4ExpMTPModel(cfg)
    inp, block, mixer = draft.input_layer, draft.modules[1], draft.stack_out.mixer
    for module in (inp, block, mixer):
        module.load(torch.device("cuda:0"))
    x, e = state.cuda().float(), embed.cuda()
    x = x * (x.square().mean(-1, keepdim=True) + cfg.rms_norm_eps).rsqrt() * inp.norm_hidden_w
    e = inp.fc_embedding.forward(inp.pre_fc_norm_embedding.forward(e, {}), {})
    streams = inp.fc_hidden.forward(x.half().contiguous(), {}).float() + e.float().unsqueeze(-2)
    params = {"attn_mode": "flash_attn_nc"}
    prepare_for_attn(torch.zeros((1, rows), dtype=torch.long, device="cuda"), params)
    wanted = block.forward(streams.clone(), params).half()
    mixed = mixer.forward(wanted, params).half()
    fixed = block.forward(native_input.reshape_as(streams).clone(), params).half()
    fixed_mix = mixer.forward(fixed, params).half()

    def error(a, b):
        a, b = a.flatten().float(), b.flatten().float()
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        return (a - b).norm().item() / b.norm().item()

    atk, combined, y = block.attn_hc.mix(native_input.clone(), params)
    y = y.half().clone()
    by = block.attn.forward(attn_input, params)
    qa, ka, va, ga = block.attn.project_qkv(attn_input, params)
    qa, ka = block.attn.rope.apply(
        qa, ka, 0, None, None, True, block.attn.q_norm_tensor, block.attn.k_norm_tensor,
        block.attn.norm_eps, block.attn.norm_constant_bias,
    )
    from check_flash_next_qsa import incumbent_q8, q8
    q8_probe = incumbent_q8 if rotated else q8
    def attention(q, k, v):
        groups = q_heads // kv_heads
        query = q.reshape(rows, kv_heads, groups, head_dim).permute(1, 2, 0, 3).float()
        key = k.reshape(rows, kv_heads, head_dim).transpose(0, 1).unsqueeze(1).float()
        value = v.reshape(rows, kv_heads, head_dim).transpose(0, 1).unsqueeze(1).float()
        score = (query @ key.transpose(-1, -2)) / math.sqrt(head_dim)
        future = torch.ones((rows, rows), device=q.device, dtype=torch.bool).triu(1)
        result = (score.masked_fill(future, -torch.inf).softmax(-1) @ value)
        return result.permute(2, 0, 1, 3).reshape(q_shape)

    o_q8 = attention(q, q8_probe(k), q8_probe(v))
    o_src = attention(q, k, v)
    o_control = attention(qa, ka, va)
    o_incumbent = attention(qa, incumbent_q8(ka), incumbent_q8(va))
    go = (attended.float() * qg[..., head_dim:].float().sigmoid()).half().view_as(gated)
    proj_o = block.attn.project_o(gated, 1, rows, params)
    state_at_match = block.attn_hc.apply_(native_input.clone(), attn_update, atk, combined, params)
    _, _, my = block.mlp_hc.mix(attn_state, params)
    my = my.half().clone()
    moe = block.mlp
    ref_ids, ref_weights = moe.routing_fn(rows, moe.routing_cfg, expert_input.reshape(rows, hidden), {})
    mismatches = int((~(picks[:, :, None] == ref_ids[:, None, :]).any(-1)).sum().item())
    raw = moe.forward(expert_input, params)
    with patch.object(moe, "routing_fn", lambda *_: (picks, weights.half())):
        same = moe.forward(expert_input, params)

    a, b = error(native_state, wanted), error(native_mix, mixed)
    cache_parity = error(attended, o_q8)
    return {"pass": a <= 0.02 and b <= 0.02 and cache_parity <= 0.002,
            "rows": rows, "rotated": rotated,
            "input_relative_rms": error(native_input, streams),
            "identical_input_stream_relative_rms": error(native_state, fixed),
            "identical_input_mixer_relative_rms": error(native_mix, fixed_mix),
            "stream_relative_rms": a, "mixer_relative_rms": b,
            "operator_boundaries": {
                "attention_input_relative_rms": error(attn_input, y),
                "attention_update_fixed_input_relative_rms": error(attn_update, by),
                "attention_injection_fixed_update_relative_rms": error(attn_state, state_at_match),
                "expert_input_fixed_residual_relative_rms": error(expert_input, my),
                "expert_set_differences_fixed_input": mismatches,
                "expert_update_fixed_input_relative_rms": error(expert_update, raw),
                "expert_update_fixed_routes_relative_rms": error(expert_update, same),
            },
            "attention_boundaries": {
                "prepared_q_relative_rms": error(q, qa),
                "prepared_k_relative_rms": error(k, ka),
                "prepared_v_relative_rms": error(v, va),
                "gate_projection_relative_rms": error(qg[..., head_dim:], ga),
                "gated_attention_fixed_input_relative_rms": error(gated, go),
                "value_accumulation_fixed_q8_relative_rms": cache_parity,
                "q8_only_relative_rms": error(o_q8, o_src),
                "projection_pipeline_relative_rms": error(o_src, o_control),
                "attention_vs_incumbent_q8_relative_rms": error(attended, o_incumbent),
                "incumbent_q8_only_relative_rms": error(o_incumbent, o_control),
                "output_projection_fixed_input_relative_rms": error(attn_update, proj_o),
            }}


if __name__ == "__main__":
    binary, model, dest = map(Path, sys.argv[1:4])
    try:
        result = check(binary, model, "--rotated-q8" in sys.argv[4:], "--teach-probe" in sys.argv[4:])
    except (AssertionError, OSError, RuntimeError, ValueError, KeyError, TypeError,
            AttributeError, subprocess.SubprocessError) as error:
        result = {"pass": False, "error_type": type(error).__name__,
                  "locations": [x.name for x in __import__("traceback").extract_tb(error.__traceback__)[-5:]]}
    dest.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(not result["pass"])
