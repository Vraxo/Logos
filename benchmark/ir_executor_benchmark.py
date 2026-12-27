"""Measure IR conversion and IR execution overhead against the Python engine.

Phase 2 of the GPU roadmap requires that conversion overhead and execution
overhead be reported separately. For every workload this script reports:

* ``convert_s``: building the canonical IR from the Python engine's facts and rules.
* ``ir_build_s``: constructing an ``IRExecutor`` over that IR.
* ``ir_query_s``: running the query on the IR executor.
* ``engine_query_s``: running the same query on ``InferenceEngine``.

Each timing is the median of several repetitions. Before any timing is
recorded, the IR answers must equal the engine's answers exactly, or the run
fails. The results describe this machine only. They are not a GPU comparison
and are not used as a capability approval.

Usage (from the repository root):

    python benchmark/ir_executor_benchmark.py
    python benchmark/ir_executor_benchmark.py --sizes 4 8 --repeat 3 --json out.json
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from symbolic_sequence import InferenceEngine  # noqa: E402
from symbolic_sequence.inference import parse_atom  # noqa: E402
from symbolic_sequence.ir import IRBuilder  # noqa: E402
from symbolic_sequence.ir_executor import IRExecutor  # noqa: E402


def chain_workload(length: int) -> tuple[InferenceEngine, str]:
    """A parent chain with transitive ancestor rules; the query has ``length`` answers."""
    engine = InferenceEngine()
    for i in range(length):
        engine.add_fact(f"parent(p{i}, p{i + 1})")
    engine.add_rule("ancestor(?x, ?y) <- parent(?x, ?y)")
    engine.add_rule("ancestor(?x, ?z) <- parent(?x, ?y), ancestor(?y, ?z)")
    return engine, "ancestor(p0, ?d)"


def fact_scan_workload(size: int) -> tuple[InferenceEngine, str]:
    """Many independent facts and one join rule; the query scans every fact."""
    engine = InferenceEngine()
    for i in range(size):
        engine.add_fact(f"owns(o{i}, item{i})")
        engine.add_fact(f"color(item{i}, c{i % 3})")
    engine.add_rule("colored(?o, ?c) <- owns(?o, ?i), color(?i, ?c)")
    return engine, "colored(?o, ?c)"


WORKLOADS: dict[str, Callable[[int], tuple[InferenceEngine, str]]] = {
    "chain_ancestor": chain_workload,
    "fact_scan_join": fact_scan_workload,
}


def _median_seconds(action: Callable[[], object], repeat: int) -> tuple[float, object]:
    samples, result = [], None
    for _ in range(repeat):
        start = time.perf_counter()
        result = action()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples), result


def measure(name: str, size: int, repeat: int) -> dict:
    engine, query_text = WORKLOADS[name](size)
    goal = parse_atom(query_text)

    convert_s, program = _median_seconds(
        lambda: IRBuilder().build(engine.facts(), engine.rules()), repeat)
    ir_build_s, executor = _median_seconds(lambda: IRExecutor(program), repeat)
    ir_query_s, ir_answers = _median_seconds(lambda: executor.query(goal), repeat)
    engine_query_s, engine_answers = _median_seconds(lambda: engine.query_atom(goal), repeat)

    if ir_answers != engine_answers:
        raise SystemExit(f"Parity failure in {name} size={size}: IR answers differ from the engine.")

    return {
        "workload": name,
        "size": size,
        "facts": len(program.facts),
        "rules": len(program.rule_head),
        "answers": len(engine_answers),
        "convert_s": convert_s,
        "ir_build_s": ir_build_s,
        "ir_query_s": ir_query_s,
        "engine_query_s": engine_query_s,
    }


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "backend": "cpu-python-ir",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--workloads", nargs="+", default=list(WORKLOADS), choices=list(WORKLOADS))
    parser.add_argument("--json", type=Path, help="Optional path for the JSON report.")
    args = parser.parse_args()
    if args.repeat < 1 or any(s < 1 for s in args.sizes):
        parser.error("--repeat and --sizes must be positive.")

    rows = [measure(name, size, args.repeat) for name in args.workloads for size in args.sizes]
    header = f"{'workload':<16}{'size':>5}{'facts':>7}{'rules':>6}{'answers':>8}" \
             f"{'convert ms':>12}{'ir build ms':>13}{'ir query ms':>13}{'engine ms':>11}"
    print(header)
    for row in rows:
        print(f"{row['workload']:<16}{row['size']:>5}{row['facts']:>7}{row['rules']:>6}{row['answers']:>8}"
              f"{row['convert_s'] * 1000:>12.3f}{row['ir_build_s'] * 1000:>13.3f}"
              f"{row['ir_query_s'] * 1000:>13.3f}{row['engine_query_s'] * 1000:>11.3f}")
    print("Parity: IR answers equal engine answers for every row.")

    if args.json:
        report = {"environment": environment(), "repeat": args.repeat, "rows": rows}
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
