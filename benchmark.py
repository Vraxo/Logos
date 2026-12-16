"""Run and review the symbolic-sequence user-facing benchmark.

Run from this directory:
    python benchmark.py
    python benchmark.py --review
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from chat import _format_continuation, _render_dialogue_plan, _format_generation
from symbolic_sequence import (
    ActionPlanner,
    DialoguePlanner,
    SymbolicConversationModel,
    SymbolicLanguageContinuation,
)
from workspace_tools import register_workspace_tools


ROOT = Path(__file__).resolve().parent
DEFAULT_CASES = ROOT / "benchmark" / "cases.json"
DEFAULT_BASELINE = ROOT / "benchmark" / "baseline.json"
DEFAULT_OUTPUT = ROOT / "benchmark" / "results"


def run_case_with_trace(
    case: dict[str, Any],
) -> tuple[list[str], list[str] | None]:
    """Run one benchmark case and return its actual conversation stream when available."""
    language = SymbolicLanguageContinuation()

    if case["mode"] == "continuation":
        result = language.generate_text(case["prefix"])
        return [_format_continuation(result)], None

    if case["mode"] == "goal":
        with TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)
            result = model.respond_to(case["input"])
            if result.response_type == "tool_call":
                model.dispatch_tools()
                result = model.respond_to_tool_results()
            response = _format_generation(result)
            return (
                [response] if response else ["(no response)"],
                list(model.stream.values()),
            )

    if case["mode"] != "dialogue":
        raise ValueError(f"Unsupported benchmark mode: {case['mode']}")

    dialogue = DialoguePlanner(language)
    action_planner = ActionPlanner.load_default()
    responses = []
    for turn in case["turns"]:
        plan = dialogue.plan(turn)
        responses.append(_render_dialogue_plan(plan, language, action_planner))
    return responses, None


def run_case(case: dict[str, Any]) -> list[str]:
    """Return only the user-facing output for compatibility with existing callers."""
    return run_case_with_trace(case)[0]


def record_observation(record: dict[str, Any], outputs: list[str]) -> None:
    """Persist the latest response and retain every distinct observed sequence."""
    history = record.setdefault("observed_history", [])
    previous = record.get("observed_responses")
    if previous is not None and previous not in history:
        history.append(previous)
    if outputs not in history:
        history.append(outputs)
    record["observed_responses"] = outputs


def classify(
    outputs: list[str],
    record: dict[str, Any] | None,
) -> str:
    """Compare current output with human-reviewed approved/rejected records."""
    if record is None:
        return "new"

    if outputs == record.get("approved_responses"):
        return "approved"

    if outputs in record.get("rejected_responses", []):
        return "rejected"

    if record.get("approved_responses") is None:
        return "new"

    return "changed"


def load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", "<br>")


def render_report(results: list[dict[str, Any]]) -> str:
    counts = {status: sum(item["status"] == status for item in results)
              for status in ("approved", "changed", "new", "rejected")}
    lines = [
        "# Symbolic-sequence benchmark report",
        "",
        f"- Cases: **{len(results)}**",
        f"- Approved and unchanged: **{counts['approved']}**",
        f"- Changed since approval: **{counts['changed']}**",
        f"- New / awaiting first review: **{counts['new']}**",
        f"- Previously rejected output reproduced: **{counts['rejected']}**",
        "",
        "Only human-approved outputs count as approved. A changed output is not "
        "automatically a regression; it requires review.",
        "",
        "| ID | Capability | Status | Input | Current response | Previously approved |",
        "|---|---|---|---|---|---|",
    ]

    for item in results:
        case = item["case"]
        if case["mode"] == "continuation":
            input_text = f":continue {case['prefix']}"
        elif case["mode"] == "goal":
            input_text = case["input"]
        else:
            input_text = " → ".join(case["turns"])
        current = " → ".join(item["outputs"])
        previous = " → ".join(item.get("previous") or [])
        lines.append(
            f"| {case['id']} | {case['category']} | **{item['status']}** | "
            f"{escape_cell(input_text)} | {escape_cell(current)} | "
            f"{escape_cell(previous)} |"
        )

    lines.extend(["", "## Review notes", "",
                  "- **approved**: exact same response sequence as the approved baseline; skipped.",
                  "- **changed**: differs from the approved baseline; review old and new output.",
                  "- **new**: no approved baseline exists yet; review once.",
                  "- **rejected**: this exact response sequence was previously rejected; skipped.",
                  ""])
    return "\n".join(lines)


def review(results: list[dict[str, Any]], baseline: dict[str, Any]) -> None:
    for item in results:
        if item["status"] not in {"new", "changed"}:
            continue

        case = item["case"]
        print()
        print(f"[{item['status'].upper()}] {case['id']} · {case['category']}")
        if case["mode"] == "continuation":
            print(f"Input: :continue {case['prefix']}")
        elif case["mode"] == "goal":
            print(f"User: {case['input']}")
        else:
            for index, turn in enumerate(case["turns"], start=1):
                print(f"User {index}: {turn}")

        previous = item.get("previous")
        if previous is not None:
            print("Previously approved:")
            for response in previous:
                print(f"  {response}")
        print("Current response:")
        for response in item["outputs"]:
            print(f"  {response}")

        while True:
            choice = input(" [a]pprove / [r]eject / [s]kip? ").strip().casefold()
            if choice in {"a", "r", "s"}:
                break
        record = baseline["cases"].setdefault(
            case["id"],
            {"approved_responses": None, "rejected_responses": []},
        )
        if choice == "a":
            record["approved_responses"] = item["outputs"]
            print("Approved.")
        elif choice == "r":
            rejected = record.setdefault("rejected_responses", [])
            if item["outputs"] not in rejected:
                rejected.append(item["outputs"])
            print("Rejected; this exact output will not be prompted again.")
        else:
            print("Skipped; baseline unchanged.")


def evaluate(
    cases_path: Path,
    baseline_path: Path,
    output_dir: Path,
    *,
    interactive_review: bool,
) -> list[dict[str, Any]]:
    cases_document = load_json(cases_path, {})
    baseline = load_json(
        baseline_path,
        {"version": 1, "cases": {}},
    )
    if cases_document.get("version") != 1 or not isinstance(cases_document.get("cases"), list):
        raise ValueError("Invalid benchmark cases file.")
    if baseline.get("version") != 1 or not isinstance(baseline.get("cases"), dict):
        raise ValueError("Invalid benchmark baseline file.")

    results = []
    for case in cases_document["cases"]:
        outputs, stream = run_case_with_trace(case)
        record = baseline["cases"].setdefault(
            case["id"],
            {"approved_responses": None, "rejected_responses": []},
        )
        record_observation(record, outputs)
        if stream is not None:
            stream_history = record.setdefault("observed_stream_history", [])
            previous_stream = record.get("observed_stream")
            if previous_stream is not None and previous_stream not in stream_history:
                stream_history.append(previous_stream)
            if stream not in stream_history:
                stream_history.append(stream)
            record["observed_stream"] = stream
        results.append({
            "case": case,
            "outputs": outputs,
            "stream": stream,
            "previous": record.get("approved_responses"),
            "status": classify(outputs, record),
        })

    if interactive_review:
        review(results, baseline)
        for item in results:
            item["status"] = classify(
                item["outputs"],
                baseline["cases"].get(item["case"]["id"]),
            )
            record = baseline["cases"].get(item["case"]["id"])
            item["previous"] = None if record is None else record.get("approved_responses")

    save_json(baseline_path, baseline)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "latest.json", {
        "version": 1,
        "results": [
            {
                "id": item["case"]["id"],
                "category": item["case"]["category"],
                "status": item["status"],
                "inputs": (
                    item["case"].get("turns")
                    if item["case"]["mode"] == "dialogue"
                    else [item["case"].get("prefix")]
                    if item["case"]["mode"] == "continuation"
                    else [item["case"].get("input")]
                ),
                "responses": item["outputs"],
                "stream": item.get("stream"),
                "previously_approved": item["previous"],
            }
            for item in results
        ],
    })
    report = render_report(results)
    (output_dir / "report.md").write_text(report + "\n", encoding="utf-8")
    print(report)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate symbolic-sequence user-facing behavior.")
    parser.add_argument("--review", action="store_true", help="Review new and changed outputs interactively.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    evaluate(
        args.cases,
        args.baseline,
        args.output_dir,
        interactive_review=args.review,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
