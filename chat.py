"""Interactive shell for the symbolic conversation model."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from symbolic_sequence import (
    ActionPlanner,
    ConversationGeneration,
    DialoguePlanner,
    SymbolicConversationModel,
    SymbolicLanguageContinuation,
)
from symbolic_sequence.continuation_backend import BACKENDS, DEFAULT_BACKEND
from symbolic_sequence.tokens import Token, render
from symbolic_sequence.tool_execution import finish_tool_sequence
from workspace_tools import register_workspace_tools


_DIVIDER = "────────────────────────"


def _paint(text: str, code: str | None, enabled: bool) -> str:
    if not enabled or code is None:
        return text
    return f"\033[{code}m{text}\033[0m"


def _write_response(
    output_line: Callable[[str], None],
    response: str,
    color: bool,
) -> None:
    output_line(_paint(response, "1;32", color))


def _inspectable_facts(engine) -> tuple:
    """Keep static language definitions out of conversational fact inspection."""
    internal = {
        "grammar_production",
        "lexical_entry",
        "verb_frame",
        "language_start_symbol",
        "tool_available",
        "tool_effect",
        "tool_parameter",
        "tool_parameter_default",
        "tool_parameter_fallback",
        "tool_parameter_source",
        "tool_requires_confirmation",
    }
    return tuple(fact for fact in engine.facts() if fact.predicate not in internal)


def _format_generation(result: ConversationGeneration) -> str:
    """Render a completed response or expose unresolved symbolic alternatives."""
    if result.status == "ambiguous":
        candidates = (
            "- " + candidate
            for candidate in result.alternatives
        )
        return "Possible continuations:\n" + "\n".join(candidates)
    return result.text


def run_chat(
    input_line: Callable[[str], str],
    output_line: Callable[[str], None],
    *,
    color: bool = False,
    workspace: Path | str | None = None,
    continuation_backend: str = DEFAULT_BACKEND,
) -> int:
    model = SymbolicConversationModel(continuation_backend=continuation_backend)
    register_workspace_tools(model, workspace)
    engine = model.knowledge

    output_line(_paint("Symbolic-sequence · symbolic conversation", "1;36", color))
    output_line("")
    output_line(_paint("Facts", "1;34", color) + "   + parent(Mira, Leo)")
    output_line(_paint("Rules", "1;34", color) + "   :rule grandparent(?x, ?z) <- parent(?x, ?y), parent(?y, ?z)")
    output_line(_paint("Queries", "1;34", color) + "  ? grandparent(Mira, ?who)")
    output_line(_paint(
        "Plain text is interpreted as a user turn; use :continue for explicit prefix continuation.",
        "2",
        color,
    ))
    output_line("Enter :help for commands.")
    output_line("")

    first_prompt = True
    while True:
        if not first_prompt:
            output_line("")
        first_prompt = False

        output_line(_paint(_DIVIDER, "2", color))
        prompt = _paint("> ", "1;36", color)

        try:
            line = input_line(prompt)
        except (EOFError, KeyboardInterrupt):
            output_line(_paint(_DIVIDER, "2", color))
            output_line(_paint("Session ended.", "2", color))
            return 0

        output_line(_paint(_DIVIDER, "2", color))
        text = line.strip()
        if not text:
            continue

        command = text.casefold()
        if command in {":quit", ":exit"}:
            output_line(_paint("Session ended.", "2", color))
            return 0

        if command == ":help":
            _show_help(output_line, color)
            continue

        if command == ":status":
            output_line(_paint(f"Facts: {len(_inspectable_facts(engine))}", "2", color))
            output_line(_paint(f"Rules: {len(engine.rules())}", "2", color))
            output_line(_paint("Language knowledge: static", "2", color))
            output_line(_paint(f"Conversation tokens: {len(model.stream)}", "2", color))
            continue

        if command in {":facts", ":rules"}:
            items = _inspectable_facts(engine) if command == ":facts" else engine.rules()
            for item in items:
                if command == ":facts":
                    output_line(f"{item.predicate}({', '.join(item.arguments)})")
                else:
                    body = ", ".join(
                        f"{part.predicate}({', '.join(part.arguments)})"
                        for part in item.body
                    )
                    output_line(
                        f"{item.head.predicate}({', '.join(item.head.arguments)}) <- {body}"
                    )
            if not items:
                output_line(_paint("No " + command[1:] + ".", "2", color))
            continue

        if command == ":stream":
            values = model.stream.values()
            if not values:
                output_line("(empty stream)")
            else:
                for index, value in enumerate(values):
                    output_line(f"{index:04d} {value}")
            continue

        if command == ":reset":
            model.reset()
            engine = model.knowledge
            output_line(_paint("Facts and rules cleared.", "2", color))
            continue

        if command.startswith(":continue "):
            prefix = text[len(":continue "):].strip()
            if not prefix:
                output_line(_paint("Usage: :continue <text prefix>", "1;31", color))
                continue
            result = model.continue_prefix(prefix)
            response = _format_generation(result)
            if response:
                _write_response(output_line, response, color)
            continue

        if command.startswith(":") and not command.startswith(":rule "):
            output_line(_paint(f"Unknown command: {text}. Enter :help.", "1;31", color))
            continue

        try:
            if command.startswith(":rule "):
                added = engine.add_rule(text[len(":rule "):])
                response = "Rule added." if added else "That rule already exists."
                model.append_user_turn(text)
                result = model.emit_text(response)
            elif text.startswith("+ "):
                added = engine.add_fact(text[2:])
                response = "Fact added." if added else "That fact already exists."
                model.append_user_turn(text)
                result = model.emit_text(response)
            elif text.startswith("- "):
                removed = engine.retract_fact(text[2:])
                response = "Fact retracted." if removed else "No matching fact."
                model.append_user_turn(text)
                result = model.emit_text(response)
            elif text.startswith("? "):
                answers = engine.query(text[2:])
                model.append_user_turn(text)
                if not answers:
                    response = "I don't know."
                elif answers[0]:
                    response = "; ".join(
                        ", ".join(f"{key} = {value}" for key, value in answer.items())
                        for answer in answers
                    )
                else:
                    response = "true"
                result = model.emit_text(response)
            else:
                result = model.respond_to(text)

            if result.response_type == "tool_call" and result.status == "complete":
                result = finish_tool_sequence(model, result)

            response = _format_generation(result)
            if response:
                _write_response(output_line, response, color)
        except (TypeError, ValueError, RuntimeError) as error:
            output_line(_paint(f"Input error: {error}", "1;31", color))



def _format_continuation(result) -> str:
    """Format the legacy language-continuation result for benchmark consumers."""
    if result.candidate_completions:
        candidates = (
            "- " + render(Token(symbol) for symbol in candidate)
            for candidate in result.candidate_completions
        )
        return "Possible continuations:\n" + "\n".join(candidates)
    return render(Token(symbol) for symbol in result.generated_symbols)


def _render_dialogue_plan(
    plan,
    language: SymbolicLanguageContinuation,
    action_planner: ActionPlanner | None = None,
) -> str:
    """Legacy presentation helper retained for offline benchmark comparisons."""
    if plan.response_type == "goal" and plan.goal is not None:
        if action_planner is None:
            return "Goal understood."
        action = action_planner.plan(plan.goal)
        if action.status == "needs_input":
            missing = ", ".join(action.missing_arguments)
            return (
                f"Operation selected: {action.tool_name}. "
                f"Missing required input: {missing}. Nothing has been executed."
            )
        if action.status == "awaiting_confirmation":
            return (
                f"Operation planned: {action.tool_name}. "
                "It requires confirmation before execution. Nothing has been executed."
            )
        if action.status == "ready":
            return f"Operation planned: {action.tool_name}. Nothing has been executed."
        if action.status == "ambiguous":
            names = ", ".join(action.candidate_tools)
            return f"Several operations could achieve this goal: {names}."
        if action.status == "invalid_arguments":
            invalid = ", ".join(action.invalid_arguments)
            return f"The goal produced invalid tool arguments: {invalid}."
        return "I understand the goal, but no available operation declares that capability."
    if plan.response_type == "confirmation" and plan.meanings and all(
        meaning.get("ending", {}).get("sentence_type") == "declarative"
        for meaning in plan.meanings
    ):
        return ""
    if plan.response_meaning is not None:
        realization = language.realize_meaning(plan.response_meaning)
        if realization.status == "complete":
            response = render(Token(symbol) for symbol in realization.generated_symbols)
            return response[:1].upper() + response[1:]
    if plan.response_type == "answer":
        return plan.answers[0]
    if plan.response_type == "confirmation":
        return "Yes."
    if plan.response_type == "ambiguous":
        return "There is more than one possible answer."
    if plan.response_type == "unknown":
        return "I don't know."
    return "I don't understand that yet."

def _show_help(
    output_line: Callable[[str], None],
    color: bool = False,
) -> None:
    lines = (
        ("REPL commands", "1;36"),
        ("", None),
        ("  + predicate(term, term)       Add a ground fact", None),
        ("  - predicate(term, term)       Retract a ground fact", None),
        ("  :rule head(?x) <- body(?x)    Add a reusable inference rule", None),
        ("  ? predicate(term, ?variable)  Query with variables", None),
        ("", None),
        ("Plain text                     Interpret a sentence or ask a question", None),
        ("  :continue <prefix>            Continue a text prefix explicitly", None),
        ("", None),
        ("Inspection: :facts, :rules, :status, :stream, :reset, :help, :quit", None),
        ("Variables begin with ?. Rules use <- and comma-separated body expressions.", "2"),
    )
    for line, style in lines:
        output_line(_paint(line, style, color))


def _supports_color() -> bool:
    """Use ANSI styling only for an interactive terminal that supports it."""
    import os
    import sys

    if "NO_COLOR" in os.environ:
        return False
    if os.environ.get("TERM", "").casefold() == "dumb":
        return False
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive symbolic-sequence chat.")
    parser.add_argument(
        "--continuation-backend",
        choices=BACKENDS,
        default=DEFAULT_BACKEND,
        help="Symbolic kernel: 'python' (reference, default) or 'ir' (opt-in canonical-IR kernel).",
    )
    args = parser.parse_args(argv)
    return run_chat(input, print, color=_supports_color(), continuation_backend=args.continuation_backend)


if __name__ == "__main__":
    raise SystemExit(main())
