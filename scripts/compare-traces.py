#!/usr/bin/env python3
"""Compare actual greedy token IDs and report the first differing step."""

import argparse
import json
from pathlib import Path
from statistics import median


def read(path):
    rows = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            key = row["id"]
            if key in rows:
                raise RuntimeError(f"{path}: duplicate {key}")
            rows[key] = row
    return rows


def rates(row):
    elapsed = [step["elapsed_ms"] for step in row["steps"][1:]]
    return (1000 / median(elapsed)) if elapsed else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    a = parser.parse_args()
    base, candidate = read(a.baseline), read(a.candidate)
    if not base or base.keys() != candidate.keys():
        raise SystemExit("trace case sets differ")
    result = []
    for key, left in base.items():
        right = candidate[key]
        if left["input_tokens"] != right["input_tokens"]:
            raise SystemExit(f"{key}: input length differs")
        for field in ("input_sha256", "forced_ids_sha256"):
            if field in left and field in right and left[field] != right[field]:
                raise SystemExit(f"{key}: {field} differs")
        x, y = left["steps"], right["steps"]
        divergence = next((i for i, (a, b) in enumerate(zip(x, y)) if a["id"] != b["id"]), None)
        stopping = left["first_eos"] == right["first_eos"] and len(x) == len(y)
        result.append({
            "id": key,
            "greedy_match": divergence is None and stopping,
            "first_difference": None if divergence is None else {
                "position": divergence + 1,
                "baseline_id": x[divergence]["id"],
                "candidate_id": y[divergence]["id"],
                "baseline_margin": x[divergence].get("margin"),
                "candidate_margin": y[divergence].get("margin"),
            },
            "baseline_steps": len(x), "candidate_steps": len(y),
            "baseline_eos": left["first_eos"], "candidate_eos": right["first_eos"],
            "baseline_prefill_tok_s": left["input_tokens"] * 1000 / left["prefill_ms"],
            "candidate_prefill_tok_s": right["input_tokens"] * 1000 / right["prefill_ms"],
            "baseline_decode_tok_s": rates(left), "candidate_decode_tok_s": rates(right),
        })
    print(json.dumps({"all_greedy_match": all(r["greedy_match"] for r in result), "cases": result}, indent=2))


if __name__ == "__main__":
    main()
