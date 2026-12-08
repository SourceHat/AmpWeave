#!/usr/bin/env python3
"""Compare the native DSpark proposal with original EXL3 weights and eager math."""
import json
import statistics
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open

from verify_deepseek_attention_branch import cache_rows, norm, rotate


def metrics(actual, expected, *, words=True):
    if words:
        actual = torch.tensor(actual, dtype=torch.int32).short().view(torch.bfloat16)
    else:
        actual = torch.tensor(actual, dtype=torch.float32)
    a = actual.double().reshape_as(expected.cpu())
    b = expected.cpu().double()
    error = (a - b).norm() / b.norm().clamp_min(1e-30)
    return dict(relative_rms=error.item(), values=a.numel(), exact=int((a == b).sum()))

def from_words(words, width):
    return torch.tensor(words, dtype=torch.int32, device="cuda").short().view(torch.bfloat16).view(-1, width)

def verify(binary, model):
    from vllm_exl3.exl3 import make_linear_exl3
    from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import DeepseekV4ScalingRotaryEmbedding
    from vllm.models.deepseek_v4_1.common.ops.fused_compress_quant_cache import rope_quant_insert

    run = subprocess.run([binary, model], capture_output=True, timeout=420)
    if run.returncode:
        sites = ("DSpark", "DeepSeek", "cuBLAS", "EXL3", "CUDA", "out of memory")
        return dict(passed=False, native_exit=run.returncode,
                    sites=[x for x in sites if x.encode() in run.stderr])
    native = json.loads(run.stdout)
    cfg = json.loads((model / "config.json").read_bytes())["text_config"]
    files = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    layers, h, streams = cfg["num_nextn_predict_layers"], cfg["hidden_size"], cfg["hc_mult"]
    heads, dim, groups = cfg["num_attention_heads"], cfg["head_dim"], cfg["o_groups"]
    window, depth, vocab = cfg["sliding_window"], cfg["dspark_block_size"], cfg["vocab_size"]
    sizes = (cfg["dspark_num_experts_per_tok"], cfg["routed_scaling_factor"], cfg["swiglu_limit"])
    eps, hc_eps = cfg["rms_norm_eps"], cfg["hc_eps"]
    width = h * len(cfg["dspark_target_layer_ids"])
    rope = cfg["rope_scaling"]
    inv = SimpleNamespace(base=cfg["rope_theta"], rotary_dim=64,
                          max_position_embeddings=rope["original_max_position_embeddings"],
                          beta_fast=rope["beta_fast"], beta_slow=rope["beta_slow"], extrapolation_factor=1)
    phase = (torch.arange(window + depth + 32, device="cuda", dtype=torch.float32)[:, None]
             * DeepseekV4ScalingRotaryEmbedding._compute_inv_freq(inv, 1).cuda()[None, :])
    angle = torch.cat((phase.cos(), phase.sin()), dim=-1)

    @lru_cache(maxsize=None)
    def read(key):
        with safe_open(model / files[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).cuda()

    @lru_cache(maxsize=192)
    def pack(key):
        return make_linear_exl3(read(key + ".trellis"), read(key + ".suh"),
                                read(key + ".svh"), mul1=read(key + ".mul1"))

    def linear(key, x, *, raw=False):
        y = pack(key).forward(x.half().contiguous(), {"reconstruct": True}, out_dtype=torch.float32)
        return y if raw else y.bfloat16()

    def collapse(x, pre):
        return x[:, 0] if pre is None else (x.double() * pre[:, :, None]).sum(1).bfloat16()

    def prepare(root, tag, x, prev):
        branch = norm(collapse(x, prev), read(f"{root}.{tag}_norm.weight"), eps)
        prefix = f"{root}.hc_{tag}"
        flat = x.flatten(1).double()
        scores = (flat @ read(prefix + "_fn").double().T) * (flat.square().mean(-1, keepdim=True) + eps).rsqrt()
        a, b, c = read(prefix + "_scale").double()
        base = read(prefix + "_base").double()
        pre = (scores[:, :streams]*a + base[:streams]).sigmoid() + hc_eps
        post = 2 * (scores[:, streams:2*streams]*b + base[streams:2*streams]).sigmoid()
        comb = (scores[:, 2*streams:]*c + base[2*streams:]).view(len(x), streams, streams)
        comb = comb.softmax(dim=-1) + hc_eps
        for step in range(cfg["hc_sinkhorn_iters"]):
            if step:
                comb /= comb.sum(dim=-1, keepdim=True) + hc_eps
            comb /= comb.sum(dim=-2, keepdim=True) + hc_eps
        return branch, pre, post, comb

    def apply(x, delta, post, comb):
        return (comb.transpose(1, 2) @ x.double() + post[:, :, None]*delta.double()[:, None, :]).bfloat16()

    def attention(root, hidden, main, query_pos, context_pos, counts):
        p = root + ".attn"
        lora = norm(linear(p + ".wq_a", hidden), read(p + ".q_norm.weight"), eps)
        q = rotate(linear(p + ".wq_b", lora).view(-1, heads, dim), query_pos, angle)
        key = lambda x: norm(linear(p + ".wkv", x), read(p + ".kv_norm.weight"), eps)
        query_k = cache_rows(key(hidden), query_pos, angle, 1, rope_quant_insert)
        main_k = cache_rows(key(main), context_pos, angle, 1, rope_quant_insert) if len(main) else query_k[:0]
        sink = read(p + ".attn_sink").double()[None, :, None]
        start, attended = 0, []
        for request, count in enumerate(counts):
            part = slice(request * depth, (request + 1) * depth)
            keys = torch.cat((main_k[start:start+count], query_k[part])).double()
            score = (q[part].double() @ keys.T) * dim ** -0.5
            score = torch.cat((score, sink.expand(depth, -1, -1)), dim=-1)
            attended.append((score.softmax(-1)[:, :, :-1] @ keys).bfloat16())
            start += count
        y = rotate(torch.cat(attended), query_pos, angle, inverse=True).flatten(1)
        projected = [linear(f"{p}.wo_a.slice.{i}", block) for i, block in enumerate(y.chunk(groups, dim=1))]
        return linear(p + ".wo_b", torch.cat(projected, dim=1))

    def expert(root, x):
        p = root + ".ffn"
        top, scale, limit = sizes
        logits = (x.double() @ read(p + ".gate.weight").double().T).float()
        affinity = F.softplus(logits).sqrt()
        ids = torch.argsort(affinity + read(p + ".gate.bias").float(), descending=True, stable=True)[:, :top]
        weights = affinity.gather(1, ids)
        weights = scale * weights / weights.sum(-1, keepdim=True)

        def run_expert(key, a):
            gate = linear(key + ".w1", a, raw=True).clamp(max=limit)
            up = linear(key + ".w3", a, raw=True).clamp(-limit, limit)
            return linear(key + ".w2", (F.silu(gate)*up).half(), raw=True)

        out = run_expert(p + ".shared_experts", x)
        for index in ids.unique().tolist():
            row, col = torch.where(ids == index)
            out[row] += run_expert(f"{p}.experts.{index}", x[row])*weights[row, col, None]
        return out

    suffix = f"mtp.{layers - 1}"
    transition = read(suffix + ".markov_head.head.weight").bfloat16()
    embed = read(suffix + ".markov_head.embed.weight")
    noise = cfg["dspark_noise_token_id"]

    def sample(base, anchor):
        prev = torch.tensor(anchor, dtype=torch.long, device="cuda")
        steps, gaps = [], []
        for score in base.bfloat16().view(-1, depth, vocab).unbind(dim=1):
            combined = score + F.linear(embed[prev], transition)
            prev = combined.argmax(dim=-1)
            pair = combined.topk(2, dim=-1).values.float()
            gaps.append((pair[:, 0] - pair[:, 1]).min().item())
            steps.append(prev)
        return torch.stack(steps, dim=1).tolist(), min(gaps)

    stages = []
    for case in native["cases"]:
        layout = case["requests"]
        query_pos = torch.cat([torch.arange(p, p + depth, device="cuda") for p, _ in layout])
        context_pos = torch.cat([torch.arange(max(0, p-window), p, device="cuda") for p, _ in layout])
        counts = [min(window, p) for p, _ in layout]
        anchor = [a for _, a in layout]
        active = dict(case["observed"])
        observed_ffn = dict(case["expert_results"])
        trace = {}
        isolated = {}
        if len(context_pos):
            seeds = torch.tensor(anchor, device="cuda").repeat_interleave(torch.tensor(counts, device="cuda"))
            i = context_pos[:, None] * width + torch.arange(width, device="cuda")[None, :]
            signal = (((i*53 + i//41*13 + seeds[:, None]*37) % 257).float() / 128 - 1).bfloat16()
            main = norm(linear("mtp.0.main_proj", signal), read("mtp.0.main_norm.weight"), eps)
            trace["context"] = metrics(active["context"], main)
            native_context = from_words(active["context"], h)
        else:
            main = torch.empty((0, h), dtype=torch.bfloat16, device="cuda")
            native_context = main
        ids = [x for a in anchor for x in [a, *([noise] * (depth - 1))]]
        with safe_open(model / files["embed.weight"], framework="pt", device="cpu") as f:
            table = f.get_slice("embed.weight")
            x = torch.cat([table[i:i+1] for i in ids]).cuda().bfloat16()
        state = x[:, None, :].expand(-1, streams, -1).contiguous()
        pre = None
        for layer in range(layers):
            root = f"mtp.{layer}"
            native_query = from_words(active[f"attention_input{layer}"], h)
            same_attention = attention(root, native_query, native_context, query_pos, context_pos, counts)
            native_ffn = from_words(active[f"expert_input{layer}"], h)
            isolated[f"attention{layer}"] = metrics(active[f"attention_output{layer}"], same_attention)
            isolated[f"experts{layer}"] = metrics(observed_ffn[layer], expert(root, native_ffn), words=False)
            hidden, pre, post, comb = prepare(root, "attn", state, pre)
            state = apply(state, attention(root, hidden, main, query_pos, context_pos, counts), post, comb)
            hidden, pre, post, comb = prepare(root, "ffn", state, pre)
            state = apply(state, expert(root, hidden).bfloat16(), post, comb)
            trace[f"layer{layer}"] = metrics(active[f"layer{layer}"], state)
        normal = norm(collapse(state, pre), read(suffix + ".norm.weight"), eps)
        trace["normalized"] = metrics(active["normalized"], normal)
        scores = linear("head", normal, raw=True)
        trace["base_scores"] = metrics(case["base_scores"], scores, words=False)
        native_base = torch.tensor(case["base_scores"], device="cuda").reshape_as(scores)
        same, gap = sample(native_base, anchor)
        reference, ref_gap = sample(scores, anchor)
        expected = case["proposals"]
        limit = all(x["relative_rms"] <= (.035 if k == "base_scores" else .02) for k, x in trace.items())
        cache_exact = case["prepared_exact"] and case["independent_anchor"] and case["repeat_exact"]
        passed = (limit and cache_exact and same == expected and reference == expected)
        fresh = 1000*statistics.median(case["samples_s"])
        after = 1000*statistics.median(case["fresh_after_s"])
        cached = 1000*statistics.median(case["cached_samples_s"])
        stages.append(dict(passed=passed, requests=len(layout), rows=sum(counts),
                           checked_proposals=len(layout)*depth, exact_markov=same == expected,
                           exact_proposal=reference == expected, repeat_exact=case["repeat_exact"],
                           same_base_min_margin=gap, reference_min_margin=ref_gap,
                           native_median_ms=fresh, cached_median_ms=cached, native_after_ms=after,
                           fresh_mad_ms=1000*statistics.median(abs(x-fresh/1000) for x in case["samples_s"]),
                           cached_mad_ms=1000*statistics.median(abs(x-cached/1000) for x in case["cached_samples_s"]),
                           after_mad_ms=1000*statistics.median(abs(x-after/1000) for x in case["fresh_after_s"]),
                           prepared_context_exact=cache_exact,
                           stages=trace, same_input_branches=isolated))
    same_batch = native["cases"][0]["proposals"][0] == native["cases"][1]["proposals"][0]
    return dict(passed=same_batch and all(c["passed"] for c in stages),
                batch_independent=same_batch, cases=stages, load_s=native["load_s"], layout=native["layout"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    binary, model, report = map(Path, sys.argv[1:4])
    try:
        with torch.inference_mode():
            result = verify(binary, model)
    except Exception as error:
        trace = error.__traceback__
        while trace.tb_next is not None:
            trace = trace.tb_next
        result = dict(passed=False, error_type=type(error).__name__,
                      site=trace.tb_frame.f_code.co_name, line=trace.tb_lineno)
    with report.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    raise SystemExit(not result["passed"])
