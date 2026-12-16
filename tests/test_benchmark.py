import json
import unittest
from pathlib import Path

from benchmark import classify, record_observation


class BenchmarkBaselineTests(unittest.TestCase):
    def test_unseen_case_requires_first_review(self):
        self.assertEqual("new", classify(["Hello."], None))

    def test_exact_approved_output_is_skipped(self):
        record = {
            "approved_responses": ["Yes."],
            "rejected_responses": [],
        }
        self.assertEqual("approved", classify(["Yes."], record))

    def test_changed_approved_output_requires_review(self):
        record = {
            "approved_responses": ["Yes."],
            "rejected_responses": [],
        }
        self.assertEqual("changed", classify(["I don't know."], record))

    def test_exact_previously_rejected_output_is_skipped(self):
        record = {
            "approved_responses": ["Yes."],
            "rejected_responses": [["No."]],
        }
        self.assertEqual("rejected", classify(["No."], record))

    def test_unapproved_case_stays_new_until_decided(self):
        record = {
            "approved_responses": None,
            "rejected_responses": [["No."]],
        }
        self.assertEqual("new", classify(["Yes."], record))

    def test_observation_history_preserves_old_and_new_responses_without_approval(self):
        record = {
            "approved_responses": None,
            "rejected_responses": [],
            "observed_responses": ["I don't know."],
        }

        record_observation(record, ["What path should I use?"])
        record_observation(record, ["What path should I use?"])

        self.assertEqual(["What path should I use?"], record["observed_responses"])
        self.assertEqual(
            [["I don't know."], ["What path should I use?"]],
            record["observed_history"],
        )
        self.assertIsNone(record["approved_responses"])

    def test_initial_suite_has_seventy_eight_unique_cases(self):
        path = Path(__file__).resolve().parents[1] / "benchmark" / "cases.json"
        with path.open("r", encoding="utf-8") as file:
            cases = json.load(file)["cases"]
        identifiers = [case["id"] for case in cases]
        self.assertEqual(78, len(cases))
        self.assertEqual(len(identifiers), len(set(identifiers)))


if __name__ == "__main__":
    unittest.main()
