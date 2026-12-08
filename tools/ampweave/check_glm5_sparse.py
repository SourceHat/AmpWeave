"""Compare an AmpWeave sparse block with ExLlamaV3 on identical synthetic rows."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import torch


def load_reference(model_dir, layer):
    if importlib.util.find_spec("exllamav3_ext") is None:
        raise RuntimeError("precompiled ExLlamaV3 extension required")
    from exllamav3.model.config import Config
    from exllamav3.modules.mla_attn import MLAttention

    cfg = Config.from_directory(str(model_dir))
    block = MLAttention(
        config=cfg,
        key=f"model.language_model.layers.{layer}.self_attn",
        layer_idx=layer,
        hidden_size=cfg.hidden_size,
        num_q_heads=cfg.num_q_heads,
        kv_lora_rank=cfg.kv_lora_rank,
        qk_nope_head_dim=cfg.qk_nope_head_dim,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        v_head_dim=cfg.v_head_dim,
        q_lora_rank=cfg.q_lora_rank,
        rope_settings=None,
        sm_scale=cfg.sm_scale,
        rms_norm_eps=cfg.rms_norm_eps,
        qmap="block.attn",
        out_dtype=torch.float32,
        select_hq_bits=2,
        indexer_mode=cfg.indexer_types[layer],
        index_n_heads=cfg.index_n_heads,
        index_head_dim=cfg.index_head_dim,
        index_topk=cfg.index_topk,
        index_kpool=cfg.index_kpool,
        index_kpool_tail=cfg.index_kpool_tail,
    )
    block.load(torch.device("cuda:0"))
    return cfg, block


def incumbent(block, cfg, inputs, prefix, precision, trials, native_pools=None):
    from exllamav3.cache.mla import CacheLayer_MLA_fp16, CacheLayer_MLA_quant
    from exllamav3.constants import PAGE_SIZE

    device = block.device
    count = (inputs.shape[1] + PAGE_SIZE - 1) // PAGE_SIZE
    capacity = count * PAGE_SIZE
    if precision == "q8":
        cache = CacheLayer_MLA_quant(cfg, block, 0, capacity, 8, 8)
    else:
        cache = CacheLayer_MLA_fp16(cfg, block, 0, capacity)
    cache.alloc(device)
    table = torch.arange(count - 1, -1, -1, dtype=torch.int32, device=device).unsqueeze(0)
    for base in range(0, prefix, 511):
        x = inputs[:, base:min(prefix, base + 511)].to(device)
        ckv = block.kv_a_proj_with_mqa.forward(x, {})
        ckv = block.kv_a_layernorm.forward(ckv.contiguous(), {}, out_dtype=torch.float16)
        keys = block._indexer_keys(x, {}, base, None, None, None)
        start = torch.tensor([base], dtype=torch.int32, device=device)
        cache.update_kv_direct(start, table, ckv, x[..., :0], x.shape[1])
        cache.update_idx_direct(start, table, keys, x.shape[1])
        block._update_pool_plane(cache, table, [base], x.shape[1])
    x = inputs[:, prefix:].to(device)
    starts = torch.tensor([prefix], dtype=torch.int32, pin_memory=True)

    def step():
        return block.forward(x, {
            "position": prefix,
            "attn_mode": "flash_attn",
            "cache": cache,
            "block_table": table,
            "cache_seqlens": starts,
        })

    step()
    torch.cuda.synchronize()
    times = []
    for _ in range(trials):
        start = time.perf_counter()
        y = step()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    result = y.cpu().numpy()
    diagnosis = None
    if native_pools is not None:
        from exllamav3.modules.attention_fn.dsa_triton import dsa_indexer_scores

        rows = x.shape[1]
        group = cfg.index_kpool
        budget = cfg.index_topk // group
        _, query_latent = block.project_q(x, {}, return_resid=True)
        qs = block.idx_wq_b.forward(query_latent, {}).reshape(rows, cfg.index_n_heads, cfg.index_head_dim)
        w = block.idx_weights.forward(x, {}).reshape(rows, cfg.index_n_heads)
        scores = dsa_indexer_scores(
            qs, w, cache.get_pool().view(-1, cfg.index_head_dim),
            prefix, group, (prefix + rows) // group, block_table=table, epp=PAGE_SIZE // group,
        )
        canonical = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :budget]
        selected = native_pools.to(device)
        last = canonical[:, -1:]
        cutoff = scores.gather(1, last)
        not_shared = (selected[..., None] != canonical[:, None]).all(dim=-1)
        scores_chosen = scores.gather(1, selected)
        margin = torch.where(not_shared, cutoff - scores_chosen, 0).abs()
        both = {
            "outsiders_per_row": not_shared.sum(-1).tolist(),
            "max_cutoff_gap": margin.max().item(),
        }
        override = block._indexer_topk_kpool

        def forced(*_args, **_kwargs):
            group_offsets = torch.arange(group, dtype=torch.int32, device=device)
            forced_raw = (selected.int()[..., None] * group + group_offsets).flatten(1)
            vis = prefix + torch.arange(1, rows + 1, device=device, dtype=torch.int32)
            tail_offsets = torch.arange(group - 1, device=device, dtype=torch.int32)
            tail_len = vis % group
            tail_raw = (vis - tail_len)[:, None] + tail_offsets[None]
            tail_raw = torch.where(tail_offsets[None] < tail_len[:, None], tail_raw, -1)
            indices = torch.cat((forced_raw, tail_raw), dim=1)
            return torch.nn.functional.pad(indices, (0, (-indices.shape[1]) % 32), value=-1)

        try:
            block._indexer_topk_kpool = forced
            diagnosis = both, step().cpu().numpy()
        finally:
            block._indexer_topk_kpool = override
    cache.free()
    return result, statistics.median(times), diagnosis


def native(args, inputs, prefix, rows, precision):
    command = [args.binary, args.model_dir, str(args.layer), str(prefix), str(rows), precision, str(args.trials)]
    if args.selection:
        command.append("--selection")
    run = subprocess.run(
        command,
        input=inputs.numpy().tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=210,
    )
    if run.returncode:
        raise RuntimeError(run.stderr.decode(errors="replace")[:1000])
    report, output = run.stdout.split(b"\n", 1)
    latency, restore, mixed, rewind = map(float, report.split()[:4])
    results_bytes = rows * inputs.shape[-1] * 4
    pools = None
    if args.selection:
        enc = np.frombuffer(output[results_bytes:], dtype="<u8").reshape(rows, -1)
        pools = torch.from_numpy((np.uint64(0xFFFF_FFFF) - (enc & np.uint64(0xFFFF_FFFF))).astype(np.int64))
    return np.frombuffer(output[:results_bytes], dtype="<f4").reshape(1, rows, -1), {
        "median_ms": latency,
        "restore_rms": restore,
        "mixed_rms": mixed,
        "rewind_rms": rewind,
        "cache_bytes": int(report.split()[4]),
    }, pools


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("model_dir", type=Path)
    p.add_argument("--layer", type=int, default=3)
    p.add_argument("--cases", nargs="+", default=["0:1", "255:4", "2052:4", "16406:4"])
    p.add_argument("--precision", nargs="+", choices=["fp16", "q8"], default=["fp16", "q8"])
    p.add_argument("--trials", type=int, default=7)
    p.add_argument("--selection", action="store_true", help="Diagnose one fully sparse slab with matched selections")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert visible.startswith("GPU-") and "," not in visible and torch.cuda.device_count() == 1
    cfg, block = load_reference(args.model_dir, args.layer)
    results = []
    for case in args.cases:
        prefix, rows = map(int, case.split(":"))
        rng = torch.Generator().manual_seed(4161 + prefix)
        x = torch.randn((1, prefix + rows, cfg.hidden_size), generator=rng, dtype=torch.float16)
        for precision in args.precision:
            actual, stats, pools = native(args, x, prefix, rows, precision)
            expected, legacy_ms, diagnosis = incumbent(block, cfg, x, prefix, precision, args.trials, pools)
            assert actual.shape == expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all()
            ref = expected.astype(np.float64)
            error = float(np.linalg.norm(actual.astype(np.float64) - ref) / max(np.linalg.norm(ref), 1e-20))
            limit = 0.018 if precision == "fp16" else 0.025
            results.append({
                "prefix": prefix, "rows": rows, "precision": precision,
                "legacy_median_ms": legacy_ms, "incumbent_relative_rms": error,
                "max_relative_rms": limit, "checked_values": actual.size,
                "native": stats, "pass": error <= limit,
            })
            if diagnosis is not None:
                diag, forced = diagnosis
                ref = forced.astype(np.float64)
                diag["forced_selection_rms"] = float(
                    np.linalg.norm(actual.astype(np.float64) - ref) / max(np.linalg.norm(ref), 1e-20)
                )
                results[-1]["selection"] = diag
            args.output.write_text(json.dumps({
                "pass": all(r["pass"] for r in results),
                "model_dir": args.model_dir.name, "layer": args.layer,
                "completed_cases": len(results),
                "expected_cases": len(args.cases) * len(args.precision),
                "cases": results,
            }, indent=2) + "\n")
    if not all(r["pass"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        if "--output" in sys.argv:
            output = Path(sys.argv[sys.argv.index("--output") + 1])
            payload = json.loads(output.read_text()) if output.exists() else {}
            payload.update(pass_=False, error_type=type(e).__name__, detail=str(e)[:1000])
            payload["pass"] = payload.pop("pass_")
            output.write_text(json.dumps(payload, indent=2) + "\n")
        raise SystemExit(1)
