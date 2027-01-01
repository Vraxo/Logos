"""Locate the first divergence between the Python and IR continuation backends.

``benchmark/ir_capability_parity.py`` answers *whether* a case matches. This tool
answers *where* it stops matching: for each case it runs both backends through the
public API and reports the first differing response or trace element, with the path
into the nested structure and a short window of context from each side.

It is diagnostic only. It does not approve behavior and does not change any expectation.

Usage:
    python benchmark/trace_compare.py --case ss-078
    python benchmark/trace_compare.py --all --output divergences.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONTEXT = 2  # elements of context shown on each side of a sequence divergence


def first_divergence(left, right, path: str = "$"):
    """Return the first point where two JSON-like values differ, or ``None``.

    The result is ``{"path", "left", "right"}``. For sequences whose lengths differ,
    the first index past the shorter one is reported, with None on the shorter side.
    Dicts are compared by sorted key, so key order does not matter.
    """
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right), key=str):
            if key not in left or key not in right:
                return {"path": f"{path}.{key}", "left": left.get(key, None), "right": right.get(key, None)}
            found = first_divergence(left[key], right[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        for index in range(min(len(left), len(right))):
            found = first_divergence(left[index], right[index], f"{path}[{index}]")
            if found:
                return found
        if len(left) != len(right):
            index = min(len(left), len(right))
            return {
                "path": f"{path}[{index}]",
                "left": left[index] if index < len(left) else None,
                "right": right[index] if index < len(right) else None,
                "length": {"left": len(left), "right": len(right)},
            }
        return None
    if type(left) is not type(right) or left != right:
        return {"path": path, "left": left, "right": right}
    return None


def _window(sequence, index: int):
    start = max(0, index - CONTEXT)
    return sequence[start : index + CONTEXT + 1]


def compare_results(python_result: dict, ir_result: dict) -> dict:
    """Compare one case's ``{"responses", "trace"}`` from each backend."""
    report = {"responses_identical": python_result["responses"] == ir_result["responses"],
              "trace_identical": python_result["trace"] == ir_result["trace"],
              "first_divergence": None}
    divergence = first_divergence(python_result, ir_result)
    if divergence is None:
        return report
    report["first_divergence"] = divergence
    # Show a window of the trace around the divergence when it lies inside the trace.
    parts = divergence["path"].split(".")
    if parts[0] == "$" and len(parts) > 1 and parts[1].startswith("trace["):
        index = int(parts[1][len("trace["):].split("]")[0])
        report["trace_context"] = {
            "python": _window(python_result["trace"], index),
            "ir": _window(ir_result["trace"], index),
        }
    return report


def run_backends(case: dict) -> tuple[dict, dict]:
    import benchmark

    results = {}
    for backend in ("python", "ir"):
        responses, trace = benchmark.run_case_with_trace(case, continuation_backend=backend)
        results[backend] = {"responses": responses, "trace": trace}
    return results["python"], results["ir"]


def compare_case(case: dict) -> dict:
    python_result, ir_result = run_backends(case)
    return {"case": case["id"], **compare_results(python_result, ir_result)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", default=str(ROOT / "benchmark" / "cases.json"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", help="Case ID, for example ss-078.")
    group.add_argument("--all", action="store_true", help="Compare every case.")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))["cases"]
    if args.case:
        selected = [case for case in cases if case["id"] == args.case]
        if not selected:
            parser.error(f"unknown case: {args.case}")
    else:
        selected = cases

    reports = [compare_case(case) for case in selected]
    divergent = [report for report in reports if report["first_divergence"] is not None]
    summary = {"cases": len(reports), "divergent": [report["case"] for report in divergent], "reports": reports}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if not divergent else 1


if __name__ == "__main__":
    raise SystemExit(main())
