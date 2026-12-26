"""Measure Logos runtime costs independently from capability evaluation."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

from benchmark import run_case_with_trace


ROOT = Path(__file__).resolve().parent
DEFAULT_CASES = ROOT / "benchmark" / "cases.json"
DEFAULT_SCENARIOS = ROOT / "benchmark" / "performance" / "scenarios.json"
DEFAULT_OUTPUT = ROOT / "benchmark" / "performance" / "results"


def percentile(values: list[float], percentile_value: float) -> float:
    """Return a nearest-rank percentile without external dependencies."""
    if not values:
        raise ValueError("Percentiles require at least one value.")
    if not 0 < percentile_value <= 100:
        raise ValueError("Percentile must be in the range (0, 100].")
    ordered = sorted(values)
    rank = max(1, int((percentile_value / 100) * len(ordered) + 0.999999))
    return ordered[rank - 1]


def load_scenarios(scenarios_path: Path, cases_path: Path) -> list[dict]:
    with scenarios_path.open("r", encoding="utf-8") as file:
        document = json.load(file)
    with cases_path.open("r", encoding="utf-8") as file:
        cases_document = json.load(file)

    if document.get("version") != 1 or not isinstance(document.get("scenarios"), list):
        raise ValueError("Invalid performance scenarios file.")
    if not isinstance(cases_document.get("cases"), list):
        raise ValueError("Invalid capability cases file.")

    cases_by_id = {case["id"]: case for case in cases_document["cases"]}
    scenarios = document["scenarios"]
    identifiers = [scenario.get("id") for scenario in scenarios]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Performance scenario identifiers must be unique.")

    resolved = []
    for scenario in scenarios:
        scenario_id = scenario.get("id")
        case_id = scenario.get("case_id")
        if not isinstance(scenario_id, str) or not scenario_id:
            raise ValueError("Every performance scenario needs an id.")
        if case_id not in cases_by_id:
            raise ValueError(f"Unknown capability case for performance scenario {scenario_id}: {case_id}")
        resolved.append({**scenario, "case": cases_by_id[case_id]})
    return resolved


def measure_case(case: dict) -> dict:
    """Measure runtime without tracing, then measure memory in a separate run."""
    wall_start = time.perf_counter_ns()
    cpu_start = time.process_time_ns()
    _, trace = run_case_with_trace(case)
    cpu_ns = time.process_time_ns() - cpu_start
    wall_ns = time.perf_counter_ns() - wall_start

    tracemalloc.start()
    try:
        traced_wall_start = time.perf_counter_ns()
        run_case_with_trace(case)
        traced_wall_ns = time.perf_counter_ns() - traced_wall_start
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    generated_tokens = sum(
        1 for event in trace if event["source"] == "model"
    )
    return {
        "wall_time_ms": wall_ns / 1_000_000,
        "cpu_time_ms": cpu_ns / 1_000_000,
        "generated_tokens": generated_tokens,
        "tokens_per_second": generated_tokens / (wall_ns / 1_000_000_000)
        if wall_ns else 0.0,
        "traced_wall_time_ms": traced_wall_ns / 1_000_000,
        "tracing_overhead_percent": (
            (traced_wall_ns / wall_ns) - 1
        ) * 100 if wall_ns else 0.0,
        "trace_events": len(trace),
        "peak_traced_memory_bytes": peak_bytes,
    }


def render_report(results: list[dict]) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow([
        "Scenario",
        "Capability case",
        "Runs",
        "Median wall time (ms)",
        "P95 wall time (ms)",
        "Min wall time (ms)",
        "Max wall time (ms)",
        "Median CPU time (ms)",
        "Median traced wall time (ms)",
        "Median tracing overhead (%)",
        "Median generated tokens",
        "Median tokens/second",
        "Median peak traced memory (bytes)",
        "Median trace events",
    ])
    for item in results:
        runs = item["runs"]
        wall = [run["wall_time_ms"] for run in runs]
        cpu = [run["cpu_time_ms"] for run in runs]
        traced_wall = [run["traced_wall_time_ms"] for run in runs]
        tracing_overhead = [run["tracing_overhead_percent"] for run in runs]
        tokens = [run["generated_tokens"] for run in runs]
        throughput = [run["tokens_per_second"] for run in runs]
        memory = [run["peak_traced_memory_bytes"] for run in runs]
        trace_events = [run["trace_events"] for run in runs]
        writer.writerow([
            item["id"],
            item["case_id"],
            len(runs),
            f"{statistics.median(wall):.3f}",
            f"{percentile(wall, 95):.3f}",
            f"{min(wall):.3f}",
            f"{max(wall):.3f}",
            f"{statistics.median(cpu):.3f}",
            f"{statistics.median(traced_wall):.3f}",
            f"{statistics.median(tracing_overhead):.2f}",
            f"{statistics.median(tokens):.1f}",
            f"{statistics.median(throughput):.2f}",
            f"{statistics.median(memory):.0f}",
            f"{statistics.median(trace_events):.1f}",
        ])
    return output.getvalue()


def _git_revision() -> str | None:
    """Return the CI revision or the current local Git revision, when available."""
    configured = os.environ.get("GITHUB_SHA")
    if configured:
        return configured
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None


def _cpu_model() -> str:
    """Read a useful CPU model name on Linux, with portable fallbacks."""
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        try:
            for line in cpu_info.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.casefold().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.uname().processor or "unknown"


def _gpu_devices() -> list[dict]:
    """Describe NVIDIA devices when nvidia-smi is installed, without requiring CUDA."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return []
    query = [
        executable,
        "--query-gpu=name,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            query,
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    devices = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3:
            devices.append({
                "name": fields[0],
                "memory_total_mb": fields[1],
                "compute_capability": fields[2],
            })
    return devices


def _environment() -> dict:
    """Capture comparable host, accelerator, and source-revision metadata."""
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "logical_cpu_count": os.cpu_count(),
        "backend": "cpu-python",
        "nvidia_devices_visible": _gpu_devices(),
    }


def run_performance(
    scenarios_path: Path,
    cases_path: Path,
    output_dir: Path,
    *,
    repeats: int,
    warmups: int,
) -> list[dict]:
    if isinstance(repeats, bool) or repeats < 1:
        raise ValueError("Repeats must be at least one.")
    if isinstance(warmups, bool) or warmups < 0:
        raise ValueError("Warmups cannot be negative.")

    scenarios = load_scenarios(scenarios_path, cases_path)
    results = []
    for scenario in scenarios:
        case = scenario["case"]
        scenario_repeats = scenario.get("repeats", repeats)
        scenario_warmups = scenario.get("warmups", warmups)
        if isinstance(scenario_repeats, bool) or not isinstance(scenario_repeats, int) or scenario_repeats < 1:
            raise ValueError(f"Invalid repeat count for scenario {scenario['id']}.")
        if isinstance(scenario_warmups, bool) or not isinstance(scenario_warmups, int) or scenario_warmups < 0:
            raise ValueError(f"Invalid warmup count for scenario {scenario['id']}.")
        for _ in range(scenario_warmups):
            measure_case(case)
        runs = [measure_case(case) for _ in range(scenario_repeats)]
        results.append({
            "id": scenario["id"],
            "case_id": scenario["case_id"],
            "description": scenario.get("description", ""),
            "repeats": scenario_repeats,
            "warmups": scenario_warmups,
            "runs": runs,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    document = {
        "version": 1,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "code_revision": _git_revision(),
        "environment": _environment(),
        "repeats": repeats,
        "warmups": warmups,
        "results": results,
    }
    with (output_dir / "latest.json").open("w", encoding="utf-8", newline="\n") as file:
        json.dump(document, file, ensure_ascii=False, indent=2)
        file.write("\n")
    report_path = output_dir / "report.csv"
    report_path.write_text(render_report(results), encoding="utf-8-sig")
    print(f"Scenarios: {len(results)} · runs per scenario: {repeats} · warmups: {warmups}")
    print(f"Performance report: {report_path}")
    print(f"Raw measurements: {output_dir / 'latest.json'}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure Logos runtime performance independently of capability evaluation."
    )
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    args = parser.parse_args()
    run_performance(
        args.scenarios,
        args.cases,
        args.output_dir,
        repeats=args.repeats,
        warmups=args.warmups,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
