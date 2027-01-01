import importlib.util
import json
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("trace_compare", _ROOT / "benchmark" / "trace_compare.py")
trace_compare = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(trace_compare)

CASES = json.loads((_ROOT / "benchmark" / "cases.json").read_text(encoding="utf-8"))["cases"]


class FirstDivergenceTests(unittest.TestCase):
    def test_identical_values_have_no_divergence(self):
        value = {"responses": ["a"], "trace": [{"token": "x", "step": [1, 2]}]}
        self.assertIsNone(trace_compare.first_divergence(value, json.loads(json.dumps(value))))

    def test_reports_nested_path_of_a_changed_leaf(self):
        found = trace_compare.first_divergence({"a": [1, {"b": "x"}]}, {"a": [1, {"b": "y"}]})
        self.assertEqual(found, {"path": "$.a[1].b", "left": "x", "right": "y"})

    def test_reports_the_first_index_past_a_shorter_sequence(self):
        found = trace_compare.first_divergence([1, 2], [1, 2, 3])
        self.assertEqual(found["path"], "$[2]")
        self.assertEqual(found["length"], {"left": 2, "right": 3})

    def test_distinguishes_bool_from_int(self):
        self.assertIsNotNone(trace_compare.first_divergence({"k": 1}, {"k": True}))

    def test_dict_key_order_does_not_matter(self):
        self.assertIsNone(trace_compare.first_divergence({"a": 1, "b": 2}, {"b": 2, "a": 1}))

    def test_reports_a_key_present_on_only_one_side(self):
        found = trace_compare.first_divergence({"a": 1}, {"a": 1, "b": 2})
        self.assertEqual(found["path"], "$.b")


class CompareResultsTests(unittest.TestCase):
    def test_trace_window_is_included_for_a_trace_divergence(self):
        trace = [{"i": n} for n in range(10)]
        changed = [dict(item) for item in trace]
        changed[5] = {"i": "changed"}
        report = trace_compare.compare_results(
            {"responses": ["r"], "trace": trace},
            {"responses": ["r"], "trace": changed},
        )
        self.assertFalse(report["trace_identical"])
        self.assertTrue(report["responses_identical"])
        self.assertEqual(report["first_divergence"]["path"], "$.trace[5].i")
        self.assertEqual(len(report["trace_context"]["python"]), 5)

    def test_response_divergence_has_no_trace_window(self):
        report = trace_compare.compare_results(
            {"responses": ["a"], "trace": []},
            {"responses": ["b"], "trace": []},
        )
        self.assertFalse(report["responses_identical"])
        self.assertNotIn("trace_context", report)


class CompareCaseTests(unittest.TestCase):
    def test_a_dialogue_case_has_no_divergence_between_backends(self):
        case = next(case for case in CASES if case["id"] == "ss-078")
        report = trace_compare.compare_case(case)
        self.assertEqual(report["case"], "ss-078")
        self.assertTrue(report["responses_identical"])
        self.assertTrue(report["trace_identical"])
        self.assertIsNone(report["first_divergence"])


if __name__ == "__main__":
    unittest.main()
