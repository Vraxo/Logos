import json
import tempfile
import unittest
from pathlib import Path

from performance_benchmark import load_scenarios, percentile, render_report


class PerformanceBenchmarkTests(unittest.TestCase):
    def test_nearest_rank_percentile(self):
        self.assertEqual(4, percentile([1, 2, 3, 4, 5], 80))
        self.assertEqual(5, percentile([1, 2, 3, 4, 5], 95))

    def test_percentile_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            percentile([], 95)
        with self.assertRaises(ValueError):
            percentile([1, 2], 0)

    def test_scenarios_resolve_to_capability_cases_without_approval_state(self):
        root = Path(__file__).resolve().parents[1]
        scenarios = load_scenarios(
            root / "benchmark" / "performance" / "scenarios.json",
            root / "benchmark" / "cases.json",
        )
        self.assertEqual(
            [
                "continuation-short",
                "dialogue-multi-turn",
                "tool-single-step",
                "tool-three-step",
            ],
            [scenario["id"] for scenario in scenarios],
        )
        self.assertEqual(
            ["ss-001", "ss-025", "ss-079", "ss-081"],
            [scenario["case"]["id"] for scenario in scenarios],
        )
        self.assertEqual(3, scenarios[3]["repeats"])
        self.assertEqual(1, scenarios[3]["warmups"])

    def test_unknown_case_reference_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scenarios_path = root / "scenarios.json"
            cases_path = root / "cases.json"
            scenarios_path.write_text(
                json.dumps({
                    "version": 1,
                    "scenarios": [{"id": "missing", "case_id": "ss-999"}],
                }),
                encoding="utf-8",
            )
            cases_path.write_text(json.dumps({"cases": []}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown capability case"):
                load_scenarios(scenarios_path, cases_path)

    def test_report_contains_performance_metrics_not_capability_approval(self):
        report = render_report([{
            "id": "tool-three-step",
            "case_id": "ss-081",
            "runs": [{
                "wall_time_ms": 10.0,
                "cpu_time_ms": 8.0,
                "traced_wall_time_ms": 12.0,
                "tracing_overhead_percent": 20.0,
                "generated_tokens": 12,
                "tokens_per_second": 1200.0,
                "peak_traced_memory_bytes": 2048,
                "trace_events": 24,
            }],
        }])
        self.assertIn("Median wall time (ms)", report)
        self.assertIn("Median tokens/second", report)
        self.assertIn("Median traced wall time (ms)", report)
        self.assertIn("Median tracing overhead (%)", report)
        self.assertIn("Median trace events", report)
        self.assertNotIn("Expected output", report)
        self.assertNotIn("approved", report.casefold())


if __name__ == "__main__":
    unittest.main()
