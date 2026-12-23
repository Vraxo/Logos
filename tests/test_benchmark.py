import csv
import io
import json
import unittest
from pathlib import Path

from benchmark import (
    classify,
    make_observation,
    migrate_baseline,
    record_observation,
    render_report,
    run_case_with_trace,
    QUICK_CASE_IDS,
)


class BenchmarkBaselineTests(unittest.TestCase):
    def setUp(self):
        self.trace = [
            {"index": 0, "source": "user", "phase": "input", "token": "<user>"},
            {"index": 1, "source": "model", "phase": "response", "token": "Yes."},
        ]

    def test_unseen_case_requires_first_review(self):
        observation = make_observation(["Hello."], [])
        self.assertEqual("new", classify(observation, None))

    def test_exact_approved_response_and_trace_are_skipped(self):
        observation = make_observation(["Yes."], self.trace)
        record = {"approved": observation, "rejected": []}
        self.assertEqual("approved", classify(observation, record))

    def test_changed_trace_requires_review_even_when_final_text_is_unchanged(self):
        approved = make_observation(["Created file.txt."], self.trace)
        changed = make_observation(
            ["Created file.txt."],
            [*self.trace, {
                "index": 2,
                "source": "model",
                "phase": "tool_call",
                "token": "different_tool",
            }],
        )
        self.assertEqual(
            "changed",
            classify(changed, {"approved": approved, "rejected": []}),
        )

    def test_changed_response_requires_review(self):
        approved = make_observation(["Yes."], self.trace)
        changed = make_observation(["I don't know."], self.trace)
        self.assertEqual(
            "changed",
            classify(changed, {"approved": approved, "rejected": []}),
        )

    def test_exact_previously_rejected_observation_is_skipped(self):
        observation = make_observation(["No."], self.trace)
        record = {"approved": None, "rejected": [observation]}
        self.assertEqual("rejected", classify(observation, record))

    def test_unapproved_case_stays_new_until_decided(self):
        observation = make_observation(["Yes."], self.trace)
        record = {"approved": None, "rejected": []}
        self.assertEqual("new", classify(observation, record))

    def test_observation_history_preserves_prior_and_current_traces(self):
        previous = make_observation(["I don't know."], None)
        current = make_observation(["Created new_file.txt."], self.trace)
        record = {"approved": None, "rejected": [], "observed": previous}
        record_observation(record, current)
        record_observation(record, current)

        self.assertEqual(current, record["observed"])
        self.assertEqual([previous, current], record["history"])
        self.assertIsNone(record["approved"])

    def test_v1_baseline_migrates_without_auto_approving_outputs(self):
        old = {
            "version": 1,
            "cases": {
                "ss-078": {
                    "approved_responses": None,
                    "rejected_responses": [],
                    "observed_responses": ["Created new_file.txt."],
                    "observed_history": [["I don't know."]],
                    "observed_stream": [
                        "<user>", "Create", "a", "file", ".", "</turn>",
                        "<assistant>", "<tool_call>", "create_file", "{}", "</tool_call>", "</turn>",
                        "<tool_result>", "create_file", '{"status":"created"}', "</tool_result>",
                        "<assistant>", "Created", "new_file.txt", ".", "</turn>",
                    ],
                },
            },
        }

        migrated = migrate_baseline(old)
        record = migrated["cases"]["ss-078"]

        self.assertEqual(2, migrated["version"])
        self.assertIsNone(record["approved"])
        self.assertEqual(["I don't know."], record["history"][0]["responses"])
        self.assertEqual("user", record["observed"]["trace"][0]["source"])
        self.assertEqual("executor", record["observed"]["trace"][12]["source"])
        self.assertEqual("model", record["observed"]["trace"][-1]["source"])
        self.assertEqual("tool_call", record["observed"]["trace"][6]["phase"])
        self.assertNotIn(
            "generation",
            {event["phase"] for event in record["observed"]["trace"]},
        )

    def test_report_is_a_csv_comparison_with_complete_trace(self):
        trace = [
            {"index": 0, "source": "user", "phase": "input", "token": "<user>"},
            {"index": 1, "source": "model", "phase": "tool_call", "token": "<tool_call>"},
        ]
        observation = make_observation(
            ["Created new_file.txt.\nSecond line."],
            trace,
        )
        approved = make_observation(["Created file.txt."], [])
        report = render_report([{
            "case": {
                "id": "ss-078",
                "category": "action-planning",
                "mode": "goal",
                "input": "Create a file.",
            },
            "observation": observation,
            "previous": approved,
            "status": "changed",
        }])

        rows = list(csv.DictReader(io.StringIO(report)))
        self.assertEqual(1, len(rows))
        row = rows[0]
        self.assertEqual("ss-078", row["Case"])
        self.assertEqual("action-planning", row["Category"])
        self.assertEqual("goal", row["Mode"])
        self.assertEqual("Create a file.", row["Input"])
        self.assertEqual("Created file.txt.", row["Expected output"])
        self.assertEqual("Created new_file.txt.\nSecond line.", row["Actual output"])
        self.assertEqual("CHANGED", row["Status"])
        self.assertEqual("<tool_call>", row["Raw transcript"])

    def test_csv_report_preserves_multiline_fields_and_unapproved_output(self):
        report = render_report([{
            "case": {
                "id": "ss-001",
                "category": "continuation",
                "mode": "continuation",
                "prefix": "the cat sat on the",
            },
            "observation": make_observation(["mat\nwith a friend"], []),
            "previous": None,
            "status": "new",
        }])

        row = next(csv.DictReader(io.StringIO(report)))
        self.assertEqual(":continue the cat sat on the", row["Input"])
        self.assertEqual("— not approved —", row["Expected output"])
        self.assertEqual("mat\nwith a friend", row["Actual output"])
        self.assertEqual("NEW", row["Status"])

    def test_quick_suite_is_a_small_representative_subset(self):
        path = Path(__file__).resolve().parents[1] / "benchmark" / "cases.json"
        with path.open("r", encoding="utf-8") as file:
            cases = json.load(file)["cases"]
        by_id = {case["id"]: case for case in cases}
        self.assertTrue(set(QUICK_CASE_IDS).issubset(by_id))
        self.assertEqual(6, len(QUICK_CASE_IDS))
        self.assertLess(len(QUICK_CASE_IDS), len(cases) // 2)
        self.assertIn("continuation", {by_id[item]["mode"] for item in QUICK_CASE_IDS})
        self.assertIn("dialogue", {by_id[item]["mode"] for item in QUICK_CASE_IDS})
        self.assertIn("goal", {by_id[item]["mode"] for item in QUICK_CASE_IDS})
        self.assertEqual("action-planning", by_id["ss-078"]["category"])
        self.assertEqual("parameterized-file-creation", by_id["ss-079"]["category"])
        self.assertEqual("three-step-sequential-agentic-tool-use", by_id["ss-081"]["category"])

    def test_initial_suite_has_eighty_one_unique_cases(self):
        path = Path(__file__).resolve().parents[1] / "benchmark" / "cases.json"
        with path.open("r", encoding="utf-8") as file:
            cases = json.load(file)["cases"]
        identifiers = [case["id"] for case in cases]
        self.assertEqual(81, len(cases))
        self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_every_benchmark_mode_returns_a_trace(self):
        cases = [
            {"mode": "continuation", "prefix": "the cat sat"},
            {"mode": "dialogue", "turns": ["The cat sat on the mat."]},
            {"mode": "goal", "input": "Create a file."},
            {"mode": "goal", "input": 'Create a directory named project, then create a file named README.md inside it containing "Hello, world!".'},
            {"mode": "goal", "input": 'Create a directory named project, then create a directory named docs inside it, then create a file named README.md inside it containing "Hello, world!".'},
        ]
        for case in cases:
            with self.subTest(mode=case["mode"]):
                outputs, trace = run_case_with_trace(case)
                self.assertTrue(outputs)
                self.assertTrue(trace)
                self.assertEqual(list(range(len(trace))), [item["index"] for item in trace])


if __name__ == "__main__":
    unittest.main()
