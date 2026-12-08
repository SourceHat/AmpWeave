#!/usr/bin/env python3
"""Compare the CUDA DeepSeek index path against the installed Ampere vLLM."""

import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open


def samples(shape, seed):
    count = __import__("math").prod(shape)
    i = torch.arange(count, dtype=torch.int64, device="cuda")
    a = (i * 109 + (i // 128) * 271 + ((i // 128) >> 5) * 91 + seed * (i // 17 + 1)) % 233
    return ((a - 116).float() / 64).bfloat16().reshape(shape)


def digest(x):
    return hashlib.sha256(x.contiguous().cpu().numpy().tobytes()).hexdigest()


def compare_top(row_ids, row_slots, row_scores, expected, pages, visible, page):
    checks = dict(
        rows=expected.shape[0], selections=0, correct_sets=0, max_cutoff_gap=0.,
        score_max_abs=0., mapping_exact=True, pad_and_causality=True,
    )
    for ids, slots, scores, ref, table, n in zip(row_ids, row_slots, row_scores, expected, pages, visible, strict=True):
        chosen = [i for i in ids if i >= 0]
        want = min(len(ids), int(torch.isfinite(ref).sum()))
        valid = (len(chosen) == len(set(chosen)) == want
                 and all(i < n for i in chosen) and ids[:len(chosen)] == chosen
                 and all(i == -1 for i in ids[len(chosen):]))
        checks["pad_and_causality"] &= valid
        mapped = [table[i // page] * page + i % page if 0 <= i < n else -1 for i in ids]
        checks["mapping_exact"] &= mapped == slots
        if not valid or not chosen:
            continue
        ids_cuda = torch.tensor(chosen, device="cuda")
        loaded = ref[ids_cuda]
        values, top = torch.topk(ref, want, sorted=False)
        checks["selections"] += want
        checks["correct_sets"] += int(set(chosen) == set(top.tolist()))
        checks["max_cutoff_gap"] = max(checks["max_cutoff_gap"], (values.min() - loaded.min()).item())
        seen = torch.tensor(scores[:want], dtype=torch.float32, device="cuda")
        checks["score_max_abs"] = max(checks["score_max_abs"], (seen - loaded).abs().max().item())
    checks["passed"] = (checks["mapping_exact"] and checks["pad_and_causality"]
                        and checks["max_cutoff_gap"] < 2e-5 and checks["score_max_abs"] < 2e-5)
    return checks


def verify_case(root, native, cfg, reference):
    k_store, query_quant, compute_freq, paged_logits, publish, apply_mask = reference
    ratio, page, width = (native[key] for key in ("ratio", "page", "width"))
    heads, top, top_block, block = (native[key] for key in ("heads", "top", "top_blocks", "block"))
    regular = (width + page - 1) // page
    total = (regular + 1) * page
    table = list(reversed(range(regular)))
    fork = table[:-1] + [regular]
    positions = [
        0, ratio - 1, ratio * 32 - 2, ratio * 32 - 1, ratio * 32, ratio * 512 - 1,
        ratio * 513 - 1, ratio * width - 1, ratio * (width - 101) - 1, ratio * width - 1,
    ]
    tables = [table] * 8 + [fork] * 2
    visible = [(p + 1) // ratio for p in positions]
    positions = torch.tensor(positions, device="cuda", dtype=torch.int64)
    row_table = torch.tensor(tables, dtype=torch.int32, device="cuda")
    length = torch.tensor(visible, dtype=torch.int32, device="cuda")
    rows = len(visible)
    source = cfg["rope_scaling"]
    geometry = SimpleNamespace(base=cfg["compress_rope_theta"], rotary_dim=64,
                               max_position_embeddings=source["original_max_position_embeddings"],
                               beta_fast=source["beta_fast"], beta_slow=source["beta_slow"], extrapolation_factor=1)
    freq = compute_freq(geometry, source["factor"]).cuda()
    angles = torch.arange(regular * page * ratio, dtype=torch.float32, device="cuda")[:, None] * freq[None, :]
    rope = torch.cat([angles.cos(), angles.sin()], dim=1)

    name = f'layers.{native["gamma_layer"]}.attn.indexer.k_norm.weight'
    archive = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(root / archive[name], framework="pt", device="cpu") as shard:
        gamma = shard.get_tensor(name).cuda()

    assert native["stride"] == page * 132
    raw = torch.zeros((regular + 1, page, 132), dtype=torch.uint8, device="cuda")
    slots = torch.arange(total, device="cuda", dtype=torch.int64)
    physical = slots // page
    logical = torch.where(physical == regular, regular - 1, regular - 1 - physical)
    at = (logical * page + slots % page) * ratio + (ratio - 1)
    k_store(samples((total, 128), 9), at, rope, gamma, cfg["rms_norm_eps"], raw, slots, ratio, False)
    cache_exact = digest(raw) == native["cache_sha256"]
    weights = ((torch.arange(rows * heads, device="cuda").view(rows, heads) * 83 + 193) % 127 - 63).float() / 64

    def score(seed, observed):
        q, folded = query_quant(positions, samples((rows, heads, 128), seed),
                                rope, weights, 128 ** -0.5, heads ** -0.5, use_fp4=False)
        q_exact = digest(q.bfloat16().view(torch.int16)) == observed["sha256"]
        diff = (folded.cpu() - torch.tensor(observed["weights"]).view_as(folded)).abs().max().item()
        logits = paged_logits(q.unsqueeze(1), raw.unsqueeze(2), folded, length, row_table, width)
        return logits, q_exact, diff

    logits, q_exact, weight_error = score(35, native["q"])
    first = native["selected"]
    reshape = lambda xs, n: [xs[i * n:(i + 1) * n] for i in range(rows)]
    initial = compare_top(reshape(first["logical"], top), reshape(first["slots"], top),
                          reshape(first["scores"], top), logits, tables, visible, page)
    result = dict(ratio=ratio, rows=rows, longest_visible=width, heads=heads,
                  index_cache_bytes=raw.numel(), index_cache_bitwise=cache_exact,
                  query_bitwise=q_exact, folded_weight_max_abs=weight_error,
                  initial=initial, native_selection_seconds=native["native_s"],
                  repeat_exact=native["repeat_exact"], indexed_attention_bitwise=native["indexed_attention_bitwise"])
    accepted = (cache_exact and q_exact and weight_error < 1e-9 and initial["passed"]
                and result["repeat_exact"] and result["indexed_attention_bitwise"])
    if ratio == 1:
        want = torch.empty((rows, top_block), dtype=torch.int32, device="cuda")
        publish(logits, None, length.to(torch.int64), top_block, block, want)
        got = reshape(first["blocks"], top_block)
        newest_pinned = True
        equivalent = True
        for i, (native_blocks, ref, n) in enumerate(zip(got, want.tolist(), visible, strict=True)):
            count = (n + block - 1) // block
            valid = [b for b in native_blocks if b >= 0]
            newest_pinned &= (not count and not valid) or (count and len(valid) and valid[0] == count - 1)
            if len(valid) != min(count, top_block) or len(set(valid)) != len(valid) or any(b >= count for b in valid):
                equivalent = False
                continue
            if set(native_blocks) != set(ref):
                scores = torch.nn.functional.pad(logits[i, :n], (0, count * block - n), value=-float("inf"))
                maxima = scores.view(-1, block).amax(dim=1)
                maxima[-1] = float("inf")
                cutoff = maxima[[b for b in ref if b >= 0]].min()
                equivalent &= bool(torch.all(maxima[valid] >= cutoff - 2e-5))
        q2_logits, q2_exact, weight2_error = score(57, native["q2"])
        masked = torch.tensor(got, dtype=torch.int32, device="cuda")
        apply_mask(q2_logits, None, length.to(torch.int64), masked, block)
        refined = native["refined"]
        second = compare_top(reshape(refined["logical"], top), reshape(refined["slots"], top),
                             reshape(refined["scores"], top), q2_logits, tables, visible, page)
        result.update(candidate_limit=top_block, block_size=block, candidate_sets_equivalent=equivalent,
                      newest_block_pinned=bool(newest_pinned), refine=second, refine_query_bitwise=q2_exact,
                      refine_weight_max_abs=weight2_error)
        accepted &= equivalent and newest_pinned and q2_exact and weight2_error < 1e-9 and second["passed"]
    return dict(passed=bool(accepted), **result)


def verify(binary, root):
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import apply_candidate_mask, select_candidate_blocks
    from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import DeepseekV4ScalingRotaryEmbedding
    from vllm.models.deepseek_v4_1.common.ops import fused_indexer_q_rope_quant, indexer_k_norm_rope_store
    from vllm.v1.attention.ops.mqa_logits_triton import fp8_paged_mqa_logits_triton

    child = subprocess.run([binary, root], capture_output=True, timeout=300, check=False)
    if child.returncode:
        return dict(
            passed=False, native_exit=child.returncode,
            invalid_index=b"DeepSeek FP8 index top-k" in child.stderr,
            invalid_workspace=b"DeepSeek top-k workspace sizing" in child.stderr,
            invalid_attention=b"DeepSeek paged sparse attention" in child.stderr,
        )
    cfg = json.loads((root / "config.json").read_text())["text_config"]
    fns = (indexer_k_norm_rope_store, fused_indexer_q_rope_quant,
           DeepseekV4ScalingRotaryEmbedding._compute_inv_freq, fp8_paged_mqa_logits_triton,
           select_candidate_blocks, apply_candidate_mask)
    cases = [verify_case(root, case, cfg, fns) for case in json.loads(child.stdout)]
    hashes = {fn.__name__: hashlib.sha256(Path(inspect.getfile(fn)).read_bytes()).hexdigest() for fn in fns}
    return dict(passed=all(x["passed"] for x in cases), cases=cases, reference_sha256=hashes)


if __name__ == "__main__":
    torch.set_num_threads(2)
    binary, model, path = map(Path, sys.argv[1:])
    try:
        result = verify(binary, model)
    except Exception as error:
        final = list(__import__("traceback").walk_tb(error.__traceback__))[-1]
        result = dict(passed=False, error_type=type(error).__name__, site=final[0].f_code.co_name, line=final[1])
    with path.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    raise SystemExit(not result["passed"])
