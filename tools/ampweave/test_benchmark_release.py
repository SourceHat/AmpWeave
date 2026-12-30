import json
import unittest
from unittest.mock import patch

import benchmark_release as bench


def event(delta, finish=None):
    return b"data: " + json.dumps({
        "choices": [{"delta": delta, "finish_reason": finish}],
    }).encode()


class ReleaseBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.stream = [
            event({"role": "assistant"}),
            event({"reasoning_content": "hidden"}),
            event({"content": "one"}),
            event({"content": " two"}),
            event({}, "stop"),
            b'data: {"choices":[],"usage":{"completion_tokens":2}}',
            b"data: [DONE]",
        ]

    def test_ttft_uses_first_visible_content(self):
        times = iter([10, 11, 13, 15, 16, 17, 18])
        with patch.object(bench, "monotonic", return_value=0) as now:
            def source():
                for chunk in self.stream:
                    now.return_value = next(times)
                    yield chunk

            text, usage, ttft = bench.streamed(source(), 9)
        self.assertEqual((text, usage["completion_tokens"], ttft), ("one two", 2, 4))

    def test_interrupted_and_truncated_streams_are_not_benchmark_samples(self):
        for bad in (
            self.stream[:-1],
            self.stream[:4] + [event({}, "length")] + self.stream[5:],
            self.stream[:5] + self.stream[-1:],
            self.stream[:3] + [b'data: {"error":{"type":"failed"}}'] + self.stream[3:],
        ):
            with self.subTest(last=bad[-1]), self.assertRaises(ValueError):
                bench.streamed(bad, 0)
