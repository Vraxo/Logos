import importlib.util
import json
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "benchmark" / "ir_capability_parity.py"
_SPEC = importlib.util.spec_from_file_location("ir_capability_parity", _PATH)
parity = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(parity)
compare, run_all = parity.compare, parity.run_all

CASES = json.loads((Path(__file__).resolve().parents[1] / "benchmark" / "cases.json").read_text(encoding="utf-8"))["cases"]


# Fast continuation cases (about 1 minute on both kernels). ss-004 and ss-007
# take 90 to 220 seconds each, so they run only in the full offline comparison.
FAST_CONTINUATION_IDS = ("ss-001", "ss-002", "ss-003", "ss-005")


class IRCapabilityParityTests(unittest.TestCase):
    """Fast subset of benchmark/ir_capability_parity.py.

    The full 81-case comparison, including all dialogue, goal, and slow
    continuation cases, is the offline run ``python benchmark/ir_capability_parity.py``.
    """

    def test_fast_continuation_cases_match_the_python_kernel(self):
        subset = [case for case in CASES if case["id"] in FAST_CONTINUATION_IDS]
        self.assertEqual(len(subset), len(FAST_CONTINUATION_IDS))
        report = compare(run_all("python", subset), run_all("ir", subset))
        self.assertEqual(report["mismatches"], [])
        self.assertEqual(report["identical"], len(FAST_CONTINUATION_IDS))


if __name__ == "__main__":
    unittest.main()
