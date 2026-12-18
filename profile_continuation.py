"""Profile one Logos capability scenario without changing its execution path."""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
from pathlib import Path

from benchmark import run_case_with_trace
from performance_benchmark import DEFAULT_CASES, DEFAULT_SCENARIOS, load_scenarios


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile one Logos performance scenario.")
    parser.add_argument("--scenario", default="continuation-short")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark/performance/results/continuation-profile.txt"),
    )
    args = parser.parse_args()

    scenarios = load_scenarios(args.scenarios, args.cases)
    scenario = next((item for item in scenarios if item["id"] == args.scenario), None)
    if scenario is None:
        raise SystemExit(f"Unknown performance scenario: {args.scenario}")

    profiler = cProfile.Profile()
    profiler.enable()
    _, trace = run_case_with_trace(scenario["case"])
    profiler.disable()

    report = io.StringIO()
    report.write(f"Scenario: {scenario['id']} ({scenario['case_id']})\n")
    report.write(
        f"Generated model tokens: {sum(event['source'] == 'model' for event in trace)}\n\n"
    )
    pstats.Stats(profiler, stream=report).strip_dirs().sort_stats("cumulative").print_stats(60)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.getvalue(), encoding="utf-8")
    print(f"Profile report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
