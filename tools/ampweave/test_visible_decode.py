import unittest

from visible_decode import LONG_PREFIX, compare_long


def arm(rates):
    return {
        "phase": "complete",
        "cold": {"correct": True, "cached": 0, "visible_tps": 10},
        "restored": [{"correct": True, "cached": LONG_PREFIX, "visible_tps": rate} for rate in rates],
    }


class LongVisibleDecodeTests(unittest.TestCase):
    def setUp(self):
        self.arms = {
            "control_before": arm([9.8] * 6),
            "ampweave": arm([13.2] * 6),
            "control_after": arm([10.0] * 6),
        }

    def result(self):
        return compare_long(self.arms)["c1_long_visible_stream"]

    def test_requires_thirty_percent_against_faster_control(self):
        result = self.result()
        self.assertTrue(result["passes_30pct"])
        self.assertEqual(result["control_tps"], 10)
        self.assertAlmostEqual(result["relative_gain"], .32)
        self.arms["control_after"] = arm([10.2] * 6)
        self.assertFalse(self.result()["passes_30pct"])

    def test_rejects_incomplete_or_unverified_samples(self):
        for field, value in (("cached", LONG_PREFIX - 256), ("correct", False),
                             ("visible_tps", float("nan"))):
            with self.subTest(field=field):
                self.arms["ampweave"] = arm([13.2] * 6)
                self.arms["ampweave"]["restored"][2][field] = value
                self.assertEqual(self.result(), {"comparable": False})
        self.arms["ampweave"] = arm([13.2] * 5)
        self.assertEqual(self.result(), {"comparable": False})

    def test_rejects_a_warm_prime_or_missing_trailing_control(self):
        self.arms["ampweave"]["cold"]["cached"] = LONG_PREFIX
        self.assertEqual(self.result(), {"comparable": False})
        self.arms["ampweave"] = arm([13.2] * 6)
        del self.arms["control_after"]
        self.assertEqual(self.result(), {"comparable": False})

    def test_noisy_median_win_does_not_pass(self):
        self.arms["ampweave"] = arm([9.0, 9.0, 9.0, 18.0, 18.0, 18.0])
        result = self.result()
        self.assertTrue(result["comparable"])
        self.assertGreater(result["relative_gain"], .30)
        self.assertLess(result["relative_gain_ci95"][0], 0)
        self.assertFalse(result["passes_30pct"])

    def test_control_drift_can_invalidate_a_stable_win(self):
        self.arms["control_before"] = arm([7.0] * 6)
        result = self.result()
        self.assertTrue(result["comparable"])
        self.assertGreater(result["relative_control_drift"], result["relative_gain"])
        self.assertFalse(result["passes_30pct"])
