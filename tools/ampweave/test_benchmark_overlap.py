import unittest
from unittest.mock import MagicMock, patch

import benchmark_overlap as bench


class OverlapTests(unittest.TestCase):
    def run_trial(self, **changes):
        idle = dict(ready=1, active=0, queued=0, max_running_requests=3, requests_total=10,
                    generated_tokens_total=60, completed_total=7, failed_total=3,
                    computed_prompt_tokens_total=200, cached_prompt_tokens_total=128,
                    draft_proposed_tokens_total=5, draft_accepted_tokens_total=4)
        busy = dict(idle, active=1, requests_total=11, computed_prompt_tokens_total=328)
        end = dict(busy, requests_total=12, completed_total=8, generated_tokens_total=120,
                   computed_prompt_tokens_total=900, draft_proposed_tokens_total=55,
                   draft_accepted_tokens_total=50)
        end.update(changes)
        self.long = MagicMock()
        short = MagicMock()
        short.getresponse.return_value.__enter__.return_value.status = 200
        text = ", ".join(map(str, range(1, 21)))
        usage = {"completion_tokens": 60, "prompt_tokens": 60}
        with patch.object(bench, "metrics", return_value=idle), \
             patch.object(bench, "wait", side_effect=[busy, end, dict(idle, failed_total=4)]), \
             patch.object(bench, "submit", side_effect=[self.long, short]), \
             patch.object(bench, "streamed", return_value=(text, usage, 1.0)), \
             patch.object(bench, "monotonic", side_effect=[1.0, 4.0]):
            return bench.trial(8000, "example", 0)

    def test_counts_only_the_overlapping_prompt_and_post_first_output(self):
        measurement = self.run_trial()
        self.assertEqual(measurement["decode_tps"], 59 / 2)
        self.assertEqual(measurement["concurrent_prefill_tps"], 512 / 3)
        self.assertEqual((measurement["accepted"], measurement["proposed"]), (46, 50))
        self.long.close.assert_called_once()

    def test_rejects_unrelated_activity_or_no_prefill_progress(self):
        for changes in (dict(active=0), dict(requests_total=13), dict(generated_tokens_total=121),
                        dict(computed_prompt_tokens_total=388), dict(cached_prompt_tokens_total=256)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.run_trial(**changes)
            self.long.close.assert_called_once()
