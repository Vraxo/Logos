"""Run every capability case through both continuation backends and compare.

Phase 2 exit criterion: existing capability cases must keep identical behavior
and trace semantics. Each case runs through the public API
``SymbolicConversationModel(continuation_backend=...)``, once with ``"python"``
and once with ``"ir"``. Responses and traces must match exactly.

This script is parity evidence only. It does not approve any behavior.
Approval is a separate human review step.

Usage: python benchmark/ir_capability_parity.py [--output report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmark  # noqa: E402  (root-level benchmark.py; benchmark/ is a data directory)


def run_all(backend: str, cases) -> dict:
    results = {}
    for case in cases:
        responses, trace = benchmark.run_case_with_trace(case, continuation_backend=backend)
        results[case["id"]] = {"responses": responses, "trace": trace}
    return results


def compare(python_results: dict, ir_results: dict) -> dict:
    mismatches = [case_id for case_id in python_results if python_results[case_id] != ir_results.get(case_id)]
    return {"cases": len(python_results), "identical": len(python_results) - len(mismatches), "mismatches": mismatches}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=str(ROOT / "benchmark" / "cases.json"))
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))["cases"]
    python_results = run_all("python", cases)
    ir_results = run_all("ir", cases)
    report = compare(python_results, ir_results)
    report["by_mode"] = {}
    for case in cases:
        bucket = report["by_mode"].setdefault(case["mode"], {"cases": 0, "mismatches": 0})
        bucket["cases"] += 1
        bucket["mismatches"] += case["id"] in report["mismatches"]
    print(json.dumps(report, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if not report["mismatches"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
