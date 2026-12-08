"""Measure the existing SystemOne contract without retaining prompts or text."""

import argparse
import json
import math
from pathlib import Path
import statistics
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


def post(endpoint, body):
    req = Request(
        endpoint + "/v1/systemone",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    try:
        with build_opener(ProxyHandler({})).open(req, timeout=120) as response:
            return response.status, json.load(response), time.monotonic() - start
    except HTTPError as err:
        return err.code, None, time.monotonic() - start


def case(i, opaque=False):
    # Deliberately different option orders and IDs for the same descriptions.
    labels = ("a", "b", "c") if opaque else ("hardware", "billing", "shipping")
    order = (2, 0, 1) if opaque else (0, 1, 2)
    descriptions = (
        "Broken equipment or parts.",
        "Incorrect payments and refunds.",
        "Missing or late deliveries.",
    )
    keys = ("p", "q", "r") if opaque else ("route", "repeat", "severity")
    return {
        "state": {
            "account": 12000 + i,
            "notes": "All prior charges were correct. " * (i * 23),
            "ticket": "My card was charged twice for one order. Please refund the duplicate.",
        },
        "questions": {
            keys[0]: {
                "type": "choice",
                "instructions": "Which team should handle this ticket?",
                "criteria": {labels[j]: descriptions[j] for j in order},
            },
            keys[1]: {
                "type": "noul",
                "instructions": "Was there a duplicate charge?",
                "criteria": {"false": "One charge.", "true": "Two charges for one order."},
            },
            keys[2]: {
                "type": "score",
                "instructions": "What is the degree of impact?",
                "criteria": ["No impact", "Small impact", "Large impact"],
            },
        },
    }, labels, keys


def measurement(endpoint, model, index, rlcd, opaque=False):
    body, options, keys = case(index, opaque)
    if rlcd:
        state = body["state"]
        body["state"] = {
            "context": str(state["account"]) + " " + state["ticket"],
            "evidence": [state["notes"]] if state["notes"] else [],
        }
    code, out, seconds = post(endpoint, body)
    if code != 200:
        raise SystemExit(f"case {index}: HTTP {code}")
    assert out["model"] == model
    choice, noul, score = (out["answers"][key] for key in keys)
    assert (choice["type"], noul["type"], score["type"]) == ("choice", "noul", "score")
    route = [choice["probabilities"][key] for key in options]
    severity = [score["probabilities"][str(i)] for i in range(3)]
    assert all(math.isfinite(p) and 0 <= p <= 1 for p in route + severity + [noul["noul"]])
    assert abs(sum(route) - 1) < 1e-5 and abs(sum(severity) - 1) < 1e-5
    assert choice["choice"] == options[max(range(3), key=route.__getitem__)]
    assert abs(score["score"] - sum(i * p for i, p in enumerate(severity))) < 1e-5
    usage = out["usage"]
    assert usage["input_tokens"] > 0 and usage["output_tokens"] == 0
    return {
        "input_tokens": usage["input_tokens"],
        "probabilities": route + [noul["noul"]] + severity,
        "seconds": seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint")
    parser.add_argument("model")
    parser.add_argument("--cases", type=int, default=6)
    parser.add_argument("--rlcd", action="store_true")
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be positive")
    rows = [measurement(args.endpoint, args.model, i, args.rlcd) for i in range(args.cases)]
    again = measurement(args.endpoint, args.model, 0, args.rlcd, opaque=args.rlcd)
    delta = max(abs(a - b) for a, b in zip(rows[0]["probabilities"], again["probabilities"]))
    assert rows[0]["input_tokens"] == again["input_tokens"] and delta < 1e-6
    invalid, _, _ = post(args.endpoint, {"state": "Example.", "questions": {}})
    assert invalid == 400
    result = {
        "model": args.model,
        "rows": rows,
        "median_seconds": statistics.median(row["seconds"] for row in rows),
        "repeat_or_opaque_id_max_delta": delta,
        "invalid_status": invalid,
    }
    if args.control:
        reference = json.loads(args.control.read_text())
        assert reference["model"] == args.model and len(reference["rows"]) == len(rows)
        assert [r["input_tokens"] for r in reference["rows"]] == [r["input_tokens"] for r in rows]
        pairs = [(r["probabilities"], c["probabilities"]) for r, c in zip(rows, reference["rows"])]
        result["control_comparison"] = {
            "max_probability_delta": max(abs(x - y) for a, b in pairs for x, y in zip(a, b)),
            "max_delta_by_field": [
                max(abs(a[i] - b[i]) for a, b in pairs for i in r)
                for r in (range(3), range(3, 4), range(4, 7))
            ],
            "changed_top_choices": sum(
                max(range(3), key=a.__getitem__) != max(range(3), key=b.__getitem__)
                for a, b in pairs
            ),
            "changed_top_ordinals": sum(
                max(range(4, 7), key=a.__getitem__) != max(range(4, 7), key=b.__getitem__)
                for a, b in pairs
            ),
            "native_over_control_median": result["median_seconds"] / reference["median_seconds"],
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
