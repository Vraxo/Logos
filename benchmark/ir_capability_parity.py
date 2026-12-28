"""Run every capability case through both continuation kernels and compare.

Phase 2 exit criterion: existing capability cases must keep identical behavior
and trace semantics. This script swaps the IR kernel into the conversation model
and the static language prefix model at their construction sites. Then it runs
each case from ``benchmark/cases.json`` through the same path as the benchmark
runner, once with each kernel, and compares responses and traces exactly.

Usage: python benchmark/ir_capability_parity.py [--output report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmark  # noqa: E402
import symbolic_sequence.conversation_model as conversation_model  # noqa: E402
import symbolic_sequence.static_language as static_language  # noqa: E402
from symbolic_sequence.ir_continuation import IRSymbolicContinuation  # noqa: E402
from symbolic_sequence.symbolic_continuation import SymbolicContinuation  # noqa: E402


class _IRKernelMeta(type):
    """Make ``isinstance(x, Shim)`` accept IR kernels, as the model's type check expects."""

    def __instancecheck__(cls, instance):
        return isinstance(instance, (IRSymbolicContinuation, SymbolicContinuation))


class _IRKernelShim(metaclass=_IRKernelMeta):
    def __new__(cls, *args, **kwargs):
        return IRSymbolicContinuation(*args, **kwargs)


@contextmanager
def kernel(name: str):
    if name == "python":
        yield
        return
    if name != "ir":
        raise ValueError(f"Unknown kernel: {name}")
    saved = (conversation_model.SymbolicContinuation, static_language.SymbolicContinuation)
    conversation_model.SymbolicContinuation = _IRKernelShim
    static_language.SymbolicContinuation = _IRKernelShim
    try:
        yield
    finally:
        conversation_model.SymbolicContinuation, static_language.SymbolicContinuation = saved


def run_all(name: str, cases) -> dict:
    results = {}
    with kernel(name):
        for case in cases:
            responses, trace = benchmark.run_case_with_trace(case)
            results[case["id"]] = {"responses": responses, "trace": trace}
    return results


def compare(python_results: dict, ir_results: dict) -> dict:
    mismatches = []
    for case_id in python_results:
        if python_results[case_id] != ir_results.get(case_id):
            mismatches.append(case_id)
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
