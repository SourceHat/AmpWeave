import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmark_prefill_http import ARMS, score
from visible_decode import stream


SIZES = [32740, 32749, 32738, 32743, 32745, 32748, 2023, 2022, 2026]


def row(size, ttft, rate):
    return {"correct": True, "input": size, "cached": 0, "visible_tps": rate,
            "first_generated_s": ttft, "visible_tokens": 146, "p95_visible_gap_s": .03}


def arm(ttft, rate):
    return {
        "cold": [row(size, ttft, 20) for size in SIZES[:3]],
        "mixed": [{"overlap": True, "long": row(long, ttft, 20),
                   "short": row(short, 2, rate)}
                  for long, short in zip(SIZES[3:6], SIZES[6:], strict=True)],
    }


class PrefillHttpTests(unittest.TestCase):
    def setUp(self):
        self.arms = dict(zip(ARMS, (arm(40, 15), arm(41, 17), arm(42, 18)), strict=True))

    def test_latency_and_throughput_use_the_faster_control(self):
        result = score(self.arms, SIZES)
        self.assertAlmostEqual(result["cold_ttft"]["relative_to_faster_control"], 41 / 40)
        self.assertTrue(result["cold_ttft"]["within_5pct"])
        self.assertAlmostEqual(result["mixed_short_decode"]["relative_to_faster_control"], 17 / 18)
        self.assertFalse(result["mixed_short_decode"]["within_5pct"])
        self.assertEqual(result["mixed_short_decode"]["short_p95_gap_s"]["ampweave"], .03)
        self.assertEqual(result["mixed_short_decode"]["long_ttft_s"]["control_before"], 40)

    def test_unproven_overlap_withholds_mixed_score_only(self):
        self.arms["ampweave"]["mixed"][1]["overlap"] = False
        result = score(self.arms, SIZES)
        self.assertTrue(result["cold_ttft"]["comparable"])
        self.assertEqual(result["mixed_short_decode"], {"comparable": False})

    def test_rejects_cache_hits_wrong_lengths_and_missing_latency(self):
        for key, value in (("cached", 256), ("input", 32768), ("first_generated_s", None),
                           ("correct", False), ("visible_tokens", 140)):
            with self.subTest(key=key):
                self.arms["ampweave"] = arm(41, 17)
                self.arms["ampweave"]["cold"][0][key] = value
                self.assertEqual(score(self.arms, SIZES)["cold_ttft"], {"comparable": False})

    def test_first_generated_text_precedes_first_visible_text(self):
        text = "x" * 128
        tokenizer = SimpleNamespace(encode=lambda value, **_: SimpleNamespace(
            ids=list(range(len(value))), offsets=[(i, i + 1) for i in range(len(value))],
        ))
        frames = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"reasoning_content": "private"}}]},
            {"choices": [{"delta": {"content": text[:64]}}]},
            {"choices": [{"delta": {"content": text[64:]}, "finish_reason": "stop"}]},
            {"usage": {"completion_tokens": 134, "prompt_tokens": 2048,
                       "prompt_tokens_details": {"cached_tokens": 0}}},
        ]
        started = []
        with patch("visible_decode.urlopen") as open_stream, patch(
                "visible_decode.monotonic", side_effect=(10, 11, 12, 13, 14)):
            open_stream.return_value.__enter__.return_value = [
                b"data: " + json.dumps(frame).encode() + b"\n" for frame in frames
            ] + [b"data: [DONE]\n"]
            result, _ = stream(1, tokenizer, "test", text, 2048, on_first_visible=lambda: started.append(True))
        self.assertEqual(started, [True])
        self.assertTrue(result["correct"])
        self.assertEqual(result["first_generated_s"], 1)
        self.assertEqual(result["first_visible_s"], 2)
        self.assertEqual(result["visible_tps"], 64)
        self.assertEqual(result["p95_visible_gap_s"], 1)
