"""Run and review the Logos capability benchmark with token-level traces."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from chat import _format_generation
from symbolic_sequence import SymbolicConversationModel
from workspace_tools import register_workspace_tools


ROOT = Path(__file__).resolve().parent
DEFAULT_CASES = ROOT / "benchmark" / "cases.json"
DEFAULT_BASELINE = ROOT / "benchmark" / "baseline.json"
DEFAULT_OUTPUT = ROOT / "benchmark" / "results"
BASELINE_VERSION = 2


def _append_generation_trace(trace, model, start, result, *, input_source="user"):
    """Record input and generated token ranges from one model operation."""
    values = model.stream.values()
    end = len(values)
    generated_count = len(result.generated_tokens)
    generated_start = end - generated_count
    if generated_start < start:
        raise RuntimeError("Generated token count exceeds the new stream segment.")

    for index in range(start, generated_start):
        trace.append({
            "index": index,
            "source": input_source,
            "phase": "input",
            "token": values[index],
        })

    generated_values = values[generated_start:end]
    phase = "tool_call" if "<tool_call>" in generated_values else "response"
    for index in range(generated_start, end):
        trace.append({
            "index": index,
            "source": "model",
            "phase": phase,
            "token": values[index],
        })


def _append_executor_trace(trace, model, start):
    """Record tokens appended by the external tool executor."""
    values = model.stream.values()
    for index in range(start, len(values)):
        trace.append({
            "index": index,
            "source": "executor",
            "phase": "tool_result",
            "token": values[index],
        })


def _finish_tool_call(model, result, trace):
    """Execute only a completed model-generated call and resume generation."""
    if result.response_type != "tool_call" or result.status != "complete":
        return result

    current = model.stream.values()
    generated_count = len(result.generated_tokens)
    generated_values = current[len(current) - generated_count:] if generated_count else ()
    if "<tool_call>" not in generated_values:
        return result

    executor_start = len(model.stream)
    model.dispatch_tools()
    _append_executor_trace(trace, model, executor_start)

    response_start = len(model.stream)
    response = model.respond_to_tool_results()
    _append_generation_trace(trace, model, response_start, response)
    return response


def run_case_with_trace(case):
    """Run a case through the same conversation model used by the REPL."""
    with TemporaryDirectory() as workspace:
        model = SymbolicConversationModel()
        register_workspace_tools(model, workspace)
        trace = []

        if case["mode"] == "continuation":
            start = len(model.stream)
            result = model.continue_prefix(case["prefix"])
            _append_generation_trace(trace, model, start, result, input_source="prompt")
            response = _format_generation(result)
            return ([response] if response else ["(no response)"]), trace

        if case["mode"] == "goal":
            turns = [case["input"]]
        elif case["mode"] == "dialogue":
            turns = case["turns"]
        else:
            raise ValueError(f"Unsupported benchmark mode: {case['mode']}")

        responses = []
        for turn in turns:
            start = len(model.stream)
            result = model.respond_to(turn)
            _append_generation_trace(trace, model, start, result)
            result = _finish_tool_call(model, result, trace)
            response = _format_generation(result)
            responses.append(response if response else "(no response)")

        return responses, trace


def run_case(case):
    """Return user-facing outputs while keeping the detailed trace separately."""
    return run_case_with_trace(case)[0]


def make_observation(outputs, trace):
    """Build the complete reviewable result, not just its final wording."""
    return {"responses": outputs, "trace": trace}


def record_observation(record, observation):
    """Keep the latest observation and a deduplicated history without approving it."""
    history = record.setdefault("history", [])
    previous = record.get("observed")
    if previous is not None and previous not in history:
        history.append(previous)
    if observation not in history:
        history.append(observation)
    record["observed"] = observation


def classify(observation, record):
    """Compare both user-visible responses and the exact generated token trace."""
    if record is None:
        return "new"
    if observation == record.get("approved"):
        return "approved"
    if observation in record.get("rejected", []):
        return "rejected"
    if record.get("approved") is None:
        return "new"
    return "changed"


def _legacy_stream_trace(stream):
    """Convert a v1 flat stream to a best-effort trace while preserving token order."""
    if stream is None:
        return None

    trace = []
    index = 0
    while index < len(stream):
        token = stream[index]
        if token == "<user>":
            end = next(
                (position for position in range(index, len(stream)) if stream[position] == "</turn>"),
                len(stream) - 1,
            )
            source, phase = "user", "input"
        elif token == "<assistant>":
            end = next(
                (position for position in range(index, len(stream)) if stream[position] == "</turn>"),
                len(stream) - 1,
            )
            turn = stream[index:end + 1]
            source = "model"
            phase = "tool_call" if "<tool_call>" in turn else "response"
        elif token == "<tool_result>":
            end = next(
                (position for position in range(index, len(stream)) if stream[position] == "</tool_result>"),
                len(stream) - 1,
            )
            source, phase = "executor", "tool_result"
        else:
            end = index
            source, phase = "unknown", "control"

        for position in range(index, end + 1):
            trace.append({
                "index": position,
                "source": source,
                "phase": phase,
                "token": stream[position],
            })
        index = end + 1
    return trace


def migrate_baseline(baseline):
    """Upgrade response-only v1 review records to response-plus-trace v2 records."""
    version = baseline.get("version")
    if version == 2:
        return baseline
    if version != 1 or not isinstance(baseline.get("cases"), dict):
        raise ValueError("Invalid benchmark baseline file.")

    migrated = {"version": 2, "cases": {}}
    for case_id, old in baseline["cases"].items():
        approved_responses = old.get("approved_responses")
        approved = None if approved_responses is None else {
            "responses": approved_responses,
            "trace": None,
        }
        rejected = [
            {"responses": responses, "trace": None}
            for responses in old.get("rejected_responses", [])
        ]
        history = [
            {"responses": responses, "trace": None}
            for responses in old.get("observed_history", [])
        ]
        observed_responses = old.get("observed_responses")
        observed_stream = old.get("observed_stream")
        observed = None
        if observed_responses is not None:
            observed = {
                "responses": observed_responses,
                "trace": _legacy_stream_trace(observed_stream),
            }
            if observed not in history:
                history.append(observed)

        migrated["cases"][case_id] = {
            "approved": approved,
            "rejected": rejected,
            "observed": observed,
            "history": history,
        }

    return migrated


def load_json(path, default):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def _case_input(case):
    if case["mode"] == "continuation":
        return [":continue " + case["prefix"]]
    if case["mode"] == "goal":
        return [case["input"]]
    return list(case["turns"])


def render_trace(trace):
    if trace is None:
        return "_No token trace was captured for this observation._"
    if not trace:
        return "_The stream was empty._"

    lines = [
        "| # | Producer | Phase | Token |",
        "|---:|---|---|---|",
    ]
    for item in trace:
        token = html.escape(str(item["token"]))
        producer = {
            "user": "User",
            "prompt": "Prompt",
            "model": "Logos",
            "executor": "Executor",
        }.get(item["source"], item["source"])
        lines.append(
            f"| {item['index']:04d} | {producer} | {item['phase']} | "
            f"<code>{token}</code> |"
        )
    return "\n".join(lines)


def _render_responses(responses):
    if responses is None:
        return "_No approved response._"
    return "\n\n".join("~~~text\n" + response + "\n~~~" for response in responses)


def _summary(results):
    return {
        status: sum(item["status"] == status for item in results)
        for status in ("approved", "changed", "new", "rejected")
    }


def render_report(results):
    """Render a compact index followed by expandable, trace-first case reports."""
    counts = _summary(results)
    lines = [
        "# Logos capability benchmark",
        "",
        f"**{len(results)} cases** · "
        f"**{counts['approved']} approved** · "
        f"**{counts['changed']} changed** · "
        f"**{counts['new']} new** · "
        f"**{counts['rejected']} previously rejected**",
        "",
        "A case is approved only when both its response sequence and exact token trace match. "
        "This is a review ledger, not an automatic quality score.",
        "",
        "## Case index",
        "",
        ]

    for item in results:
        case = item["case"]
        input_text = " / ".join(_case_input(case))
        response_text = " / ".join(item["observation"]["responses"])
        lines.append(
            f"- **{item['status'].upper()}** · <code>{html.escape(case['id'])}</code> · "
            f"{html.escape(case['category'])} — "
            f"{html.escape(input_text)} → {html.escape(response_text)}"
        )

    lines.extend(["", "## Case details", ""])
    for item in results:
        case = item["case"]
        observation = item["observation"]
        previous = item.get("previous")
        inputs = _case_input(case)
        summary = (
            f"<strong>{item['status'].upper()}</strong> · "
            f"<code>{html.escape(case['id'])}</code> · "
            f"{html.escape(case['category'])} — "
            f"{html.escape(' / '.join(inputs))}"
        )
        lines.extend([
            "<details>",
            f"<summary>{summary}</summary>",
            "",
            "### Input",
            "",
        ])
        for turn_number, input_text in enumerate(inputs, start=1):
            label = "Prefix" if case["mode"] == "continuation" else (
                "Request" if case["mode"] == "goal" else f"Turn {turn_number}"
            )
            lines.extend([f"**{label}**", "", "~~~text", input_text, "~~~", ""])
        lines.extend([
            "### Current response",
            "",
            _render_responses(observation["responses"]),
            "",
            "### Generated and executed token trace",
            "",
            render_trace(observation.get("trace")),
            "",
        ])
        if previous is not None:
            lines.extend([
                "### Previously approved response",
                "",
                _render_responses(previous.get("responses")),
                "",
                "### Previously approved trace",
                "",
                render_trace(previous.get("trace")),
                "",
            ])
        lines.extend(["</details>", ""])

    lines.extend([
        "## Review meanings",
        "",
        "- **Approved:** exact response and token trace match the human-approved observation.",
        "- **Changed:** response or trace differs from the approved observation; review it.",
        "- **New:** no observation has been approved yet.",
        "- **Rejected:** this exact response-and-trace observation was previously rejected.",
        "",
    ])
    return "\n".join(lines)


def _print_observation(label, observation):
    print(label + ":")
    if observation is None:
        print("  (none)")
        return
    for response in observation.get("responses", []):
        print(f"  Response: {response}")
    for event in observation.get("trace") or []:
        print(
            f"  {event['index']:04d} "
            f"{event['source']:<8} "
            f"{event['phase']:<12} "
            f"{event['token']}"
        )
    if observation.get("trace") is None:
        print("  (no approved trace; legacy response-only approval)")


def review(results, baseline):
    for item in results:
        if item["status"] not in {"new", "changed"}:
            continue

        case = item["case"]
        print()
        print(f"[{item['status'].upper()}] {case['id']} · {case['category']}")
        for index, input_text in enumerate(_case_input(case), start=1):
            print(f"Input {index}: {input_text}")

        _print_observation("Previously approved", item.get("previous"))
        _print_observation("Current observation", item["observation"])

        while True:
            choice = input(" [a]pprove / [r]eject / [s]kip? ").strip().casefold()
            if choice in {"a", "r", "s"}:
                break

        record = baseline["cases"].setdefault(
            case["id"],
            {"approved": None, "rejected": [], "observed": None, "history": []},
        )
        if choice == "a":
            record["approved"] = item["observation"]
            print("Approved response and trace.")
        elif choice == "r":
            rejected = record.setdefault("rejected", [])
            if item["observation"] not in rejected:
                rejected.append(item["observation"])
            print("Rejected this exact response and trace.")
        else:
            print("Skipped; review decisions unchanged.")


def evaluate(cases_path, baseline_path, output_dir, *, interactive_review):
    cases_document = load_json(cases_path, {})
    baseline = migrate_baseline(load_json(
        baseline_path,
        {"version": BASELINE_VERSION, "cases": {}},
    ))
    if (
        cases_document.get("version") != 1
        or not isinstance(cases_document.get("cases"), list)
    ):
        raise ValueError("Invalid benchmark cases file.")
    if (
        baseline.get("version") != BASELINE_VERSION
        or not isinstance(baseline.get("cases"), dict)
    ):
        raise ValueError("Invalid benchmark baseline file.")

    results = []
    for case in cases_document["cases"]:
        outputs, trace = run_case_with_trace(case)
        observation = make_observation(outputs, trace)
        record = baseline["cases"].setdefault(
            case["id"],
            {"approved": None, "rejected": [], "observed": None, "history": []},
        )
        record_observation(record, observation)
        results.append({
            "case": case,
            "observation": observation,
            "previous": record.get("approved"),
            "status": classify(observation, record),
        })

    if interactive_review:
        review(results, baseline)
        for item in results:
            record = baseline["cases"].get(item["case"]["id"])
            item["status"] = classify(item["observation"], record)
            item["previous"] = None if record is None else record.get("approved")

    save_json(baseline_path, baseline)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "latest.json", {
        "version": 2,
        "summary": _summary(results),
        "results": [
            {
                "id": item["case"]["id"],
                "category": item["case"]["category"],
                "mode": item["case"]["mode"],
                "status": item["status"],
                "inputs": _case_input(item["case"]),
                "observation": item["observation"],
                "previously_approved": item["previous"],
            }
            for item in results
        ],
    })
    report_path = output_dir / "report.md"
    report_path.write_text(render_report(results) + "\n", encoding="utf-8")
    counts = _summary(results)
    print(
        f"Cases: {len(results)} · approved: {counts['approved']} · "
        f"changed: {counts['changed']} · new: {counts['new']} · "
        f"rejected: {counts['rejected']}"
    )
    print(f"Detailed report: {report_path}")
    print(f"Machine-readable results: {output_dir / 'latest.json'}")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Logos responses and their generated token traces."
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Review new and changed response-and-trace observations interactively.",
    )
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
