import copy
import unittest

from long_panel import OUTPUT, assess, bracket, grade, matched


def arm(decode, combined):
    cold = [{"input": 16384, "output": OUTPUT, "cached": 0, "visible_tokens": 92,
             "retrieval": True, "visible_sequence": 35, "decode_tps": decode}
            for _ in range(2)]
    return {
        "cold": cold,
        "parallel": [dict(row, cached=16128) for row in cold],
        "parallel_active_peak": 2,
        "parallel_wall_tps": combined,
    }


class LongPanelTests(unittest.TestCase):
    def test_grades_ordered_whole_words_and_a_visible_integer_sequence(self):
        words = ("woodlark", "tamarind", "sundial")
        self.assertEqual(grade("Woodlark, tamarind, sundial\n1,2,3,5", words), (True, 3))
        self.assertEqual(grade("woodlarks tamarind sundial\n1 2 3", words), (False, 0))
        self.assertEqual(grade("woodlark sundial tamarind\n1 2 3", words), (False, 0))

    def test_matched_work_reports_speedup(self):
        result = assess(arm(10, 12), arm(20, 24), 16384)
        self.assertEqual(result, {"cold_comparable": True, "cold_relative_gain": 1.0,
                                  "parallel_comparable": True, "parallel_relative_gain": 1.0})

    def test_hidden_or_incomplete_decode_has_no_speed_ratio(self):
        control = arm(10, 12)
        for key, value in (("visible_tokens", 0), ("output", OUTPUT - 1), ("retrieval", False)):
            broken = copy.deepcopy(control)
            broken["cold"][0][key] = value
            result = assess(broken, arm(20, 24), 16384)
            self.assertFalse(result["cold_comparable"])
            self.assertIsNone(result["cold_relative_gain"])

    def test_rejects_unmatched_contexts_and_missing_restores(self):
        control = arm(10, 12)
        candidate = arm(20, 24)
        candidate["cold"][0]["input"] -= 1
        self.assertIsNone(assess(control, candidate, 16384)["cold_relative_gain"])
        candidate = arm(20, 24)
        candidate["parallel"][1]["cached"] = 0
        self.assertIsNone(assess(control, candidate, 16384)["parallel_relative_gain"])

    def test_two_client_requests_alone_do_not_prove_concurrency(self):
        candidate = arm(20, 24)
        candidate["parallel_active_peak"] = 1
        result = assess(arm(10, 12), candidate, 16384)
        self.assertIsNone(result["parallel_relative_gain"])
        self.assertTrue(result["cold_comparable"])

    def test_bracket_uses_the_faster_control_and_rejects_an_invalid_repeat(self):
        candidate = arm(20, 24)
        before = assess(arm(10, 12), candidate, 16384)
        control_after = arm(16, 8)
        results = bracket(before, assess(control_after, candidate, 16384))
        self.assertTrue(matched(results))
        self.assertEqual(results["cold_relative_gain"], .25)
        self.assertEqual(results["parallel_relative_gain"], 1.)
        control_after["cold"][0]["visible_tokens"] = 0
        results = bracket(before, assess(control_after, candidate, 16384))
        self.assertFalse(matched(results))
        self.assertIsNone(results["cold_relative_gain"])


if __name__ == "__main__":
    unittest.main()
