import unittest

from quality_exact import cases, compare, exact_answer


class ExactQualityTests(unittest.TestCase):
    def test_plain_answer_rejects_conflicting_results(self):
        self.assertTrue(exact_answer(" 66\n", "66"))
        self.assertFalse(exact_answer("66 or 68", "66"))

    def test_structured_answer_requires_exact_typed_values(self):
        expected = {"retries": 2, "owner": "Mira"}
        self.assertTrue(exact_answer('{"owner":"Mira", "retries":2}', expected))
        self.assertFalse(exact_answer('{"retries":2,"retries":2,"owner":"Mira"}', expected))
        self.assertFalse(exact_answer('{"retries":2.0,"owner":"Mira"}', expected))
        self.assertFalse(exact_answer('{"retries":2,"owner":"Mira","status":"OPEN"}', expected))
        self.assertFalse(exact_answer('{"count":true}', {"count": 1}))
        self.assertFalse(exact_answer('["A","B"]', ["B", "A"]))

    def test_gains_do_not_hide_a_lost_case(self):
        names = [case.name for case in cases()]
        self.assertEqual(len(names), len(set(names)))
        baseline = {name: {"correct": name != names[-1]} for name in names}
        trial = {name: {"correct": name != names[0]} for name in names}
        result = compare(baseline, trial)
        self.assertEqual(result["control_correct"], result["ampweave_correct"])
        self.assertEqual(result["lost_cases"], [names[0]])
        self.assertEqual(result["gained_cases"], [names[-1]])
        self.assertFalse(result["no_lost_cases"])
        trial.pop(names[-1])
        with self.assertRaises(ValueError):
            compare(baseline, trial)
