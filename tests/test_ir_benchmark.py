import importlib.util
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "benchmark" / "ir_executor_benchmark.py"
_SPEC = importlib.util.spec_from_file_location("ir_executor_benchmark", _PATH)
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)


class IRBenchmarkTests(unittest.TestCase):
    def test_each_workload_reports_separated_timings_after_parity_check(self):
        for name in bench.WORKLOADS:
            row = bench.measure(name, 3, 1)  # Raises SystemExit on any IR/engine answer mismatch.
            self.assertGreater(row["answers"], 0, name)
            for key in ("convert_s", "ir_build_s", "ir_query_s", "engine_query_s"):
                self.assertGreaterEqual(row[key], 0.0, key)

    def test_chain_workload_answer_count_grows_with_length(self):
        self.assertEqual(bench.measure("chain_ancestor", 5, 1)["answers"], 5)


if __name__ == "__main__":
    unittest.main()
