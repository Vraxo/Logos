"""One conversation owner and one proof-directed assistant token emitter."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .continuation_backend import CONTINUATION_TYPES, DEFAULT_BACKEND, create_continuation, validate_backend
from .dialogue_planner import DialoguePlan, DialoguePlanner
from .ir_continuation import IRSymbolicContinuation
from .inference import Atom, InferenceEngine
from .static_language import SymbolicLanguageContinuation
from .stream import TokenStream
from .symbolic_continuation import (
    ContinuationDecision,
    Expression,
    SequenceRewriteRule,
    SymbolicContinuation,
    Terminal,
    Variable,
)
from .tokens import Token, render, tokenize, tokenize_text
from .tools import ToolRegistry, ToolResult


@dataclass(frozen=True, slots=True)
class ConversationGeneration:
    """One result from the shared next-token generation loop."""

    status: str
    text: str = ""
    generated_tokens: tuple[Token, ...] = ()
    alternatives: tuple[str, ...] = ()
    response_type: str | None = None
    missing_arguments: tuple[str, ...] = ()
    tool_name: str | None = None


class SymbolicConversationModel:
    """Own the conversation context and emit every assistant reply token-by-token.

    Language interpretation and world reasoning supply symbolic response
    alternatives. They do not append assistant text. Every assistant response
    is expanded by SymbolicContinuation into this model's one shared stream.

    ToolRegistry is environmental infrastructure: it executes only complete
    tool-call markers already present in the stream and appends their results.
    It does not choose tools for the model.
    """

    def __init__(
        self,
        language_knowledge: Mapping[str, Any] | None = None,
        *,
        continuation_backend: str = DEFAULT_BACKEND,
    ) -> None:
        """Create a conversation model.

        ``continuation_backend`` selects the symbolic kernel for every continuation
        this model creates, including prefix continuation through the language model.
        ``"python"`` is the default reference. ``"ir"`` is an explicit opt-in.
        """
        self._language_knowledge = language_knowledge
        self._continuation_backend = validate_backend(continuation_backend)
        self.stream = TokenStream()
        self.knowledge = InferenceEngine(stream=self.stream)
        self.language = SymbolicLanguageContinuation(
            language_knowledge,
            inference=self.knowledge,
            continuation_backend=self._continuation_backend,
        )
        self.dialogue = DialoguePlanner(self.language)
        self.tools = ToolRegistry()
        self.tools.bind_knowledge(self.knowledge)
        self._publish_tool_catalog_capabilities()
        self._continuation: SymbolicContinuation | None = None
        self._tool_status: str | None = None
        self._tool_missing_arguments: tuple[str, ...] = ()
        self._tool_name: str | None = None
        self._tool_alternatives: tuple[str, ...] = ()
        self._generated: list[Token] = []
        self._response_type: str | None = None
        self._last_status = "idle"
        self.last_plan: DialoguePlan | None = None
        self._pending_goals: tuple[Mapping[str, Any], ...] = ()
        self._pending_goal_index = 0
        self._last_tool_result: ToolResult | None = None

    @property
    def continuation_backend(self) -> str:
        """Name of the continuation kernel in use: ``"python"`` or ``"ir"``."""
        return self._continuation_backend

    @property
    def has_continuation(self) -> bool:
        return self._continuation is not None

    def append_user_turn(self, text: str) -> None:
        """Append user text once to the model's shared conversation stream."""
        self._ensure_idle()
        self._validate_user_text(text)
        self.knowledge.append_user_turn(text)

    def receive(self, text: str) -> None:
        """Append a user turn and let the next-token kernel interpret it lazily."""
        self.append_user_turn(text)
        self.last_plan = None
        self._pending_goals = ()
        self._pending_goal_index = 0
        self._last_tool_result = None
        self._generated = []
        self._response_type = None
        self._tool_status = None
        self._tool_missing_arguments = ()
        self._tool_name = None
        self._tool_alternatives = ()
        self._set_goal_arguments({})
        self._continuation = create_continuation(self._continuation_backend,
            Expression("ConversationResponse"),
            (),
            knowledge=self.knowledge,
            stream=self.stream,
            rule_provider=self._conversation_rules_for,
        )
        self._last_status = "ready"

    def respond_to(self, text: str) -> ConversationGeneration:
        """Convenience operation: receive a user turn and generate its reply."""
        self.receive(text)
        return self.generate_response()

    def predict_next_token(self) -> ContinuationDecision:
        """Inspect the next token without mutating either model or conversation."""
        if self._continuation is None:
            return ContinuationDecision(self._last_status)
        return self._continuation.predict_next_token()

    def begin_continuation(
        self,
        goal: Expression,
        rules: Iterable[SequenceRewriteRule],
        *,
        rule_provider: Callable[[Expression], Iterable[SequenceRewriteRule]] | None = None,
    ) -> None:
        """Start a general symbolic derivation over the current shared stream."""
        continuation = create_continuation(self._continuation_backend,
            goal,
            rules,
            knowledge=self.knowledge,
            stream=self.stream,
            rule_provider=rule_provider,
        )
        self.start_continuation(continuation)

    def start_continuation(
        self,
        continuation: SymbolicContinuation | IRSymbolicContinuation,
        *,
        response_type: str = "symbolic-continuation",
    ) -> None:
        """Adopt a domain-backed continuation without taking over its generation."""
        self._ensure_idle()
        if not isinstance(continuation, CONTINUATION_TYPES):
            raise TypeError("A conversation continuation must be a supported symbolic continuation.")
        if continuation.stream is not self.stream:
            raise ValueError("A continuation must use the conversation's shared stream.")
        self._generated = []
        self._response_type = response_type
        self._continuation = continuation
        self._last_status = "ready"

    def advance(self) -> ContinuationDecision:
        """Commit exactly one token chosen by the shared symbolic continuation."""
        if self._continuation is None:
            return ContinuationDecision(self._last_status)

        decision = self._continuation.advance()
        if decision.status == "ready":
            if decision.token is None:
                raise RuntimeError("A ready generation decision must contain a token.")
            self._generated.append(decision.token)
            self._last_status = "ready"
        elif decision.status == "complete":
            self._continuation = None
            self._last_status = "complete"
        else:
            self._last_status = decision.status
            self._close_halted_turn()

        return decision

    def generate_response(self, maximum_tokens: int = 256) -> ConversationGeneration:
        """Advance the current reply one token at a time until it stops."""
        if isinstance(maximum_tokens, bool) or not isinstance(maximum_tokens, int) or maximum_tokens < 1:
            raise ValueError("Maximum generated tokens must be a positive integer.")

        while self._continuation is not None:
            if len(self._generated) >= maximum_tokens:
                prediction = self.predict_next_token()
                if prediction.status != "complete":
                    self._last_status = "generation_limit"
                    self._close_halted_turn()
                    break

            decision = self.advance()
            if decision.status != "ready" and decision.status != "complete":
                alternatives = decision.alternatives
                if decision.status == "ambiguous" and self._response_type == "prefix_continuation":
                    alternatives = self._prefix_alternatives()
                    if not alternatives:
                        alternatives = decision.alternatives
                return self._generation_result(decision.status, alternatives)

        return self._generation_result(self._last_status)

    def emit_text(self, text: str) -> ConversationGeneration:
        """Emit an environment-produced textual response through the same kernel."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("A generated response must be a non-empty string.")
        self._ensure_idle()
        symbols = tuple(token.value for token in tokenize(text))
        self._response_type = "environment_response"
        self._prepare((symbols,), include_assistant_marker=True)
        return self.generate_response()

    def continue_prefix(self, prefix: str) -> ConversationGeneration:
        """Continue a prefix by repeatedly predicting from the growing shared stream."""
        if not isinstance(prefix, str) or not prefix.strip():
            raise ValueError("A continuation prefix must be a non-empty string.")
        self._ensure_idle()
        self.append_user_turn(f":continue {prefix}")

        self.stream.append(Token("<assistant>"))
        self.stream.append_many(tokenize_text(prefix))
        continuation = self.language.continuation_for_prefix(self.stream)
        self.start_continuation(
            continuation,
            response_type="prefix_continuation",
        )
        return self.generate_response()

    def register_tool(
        self,
        name: str,
        handler: Callable[[dict[str, object]], object],
        *,
        required_fields: Iterable[str] = (),
        allowed_fields: Iterable[str] = (),
        effects: Iterable[Atom] = (),
        argument_sources: Mapping[str, str] | None = None,
        defaults: Mapping[str, object] | None = None,
        requires_confirmation: bool = True,
    ) -> None:
        """Register an executor and publish its declarative capability to inference."""
        self.tools.register(
            name,
            handler,
            required_fields=required_fields,
            allowed_fields=allowed_fields,
            effects=effects,
            argument_sources=argument_sources,
            defaults=defaults,
            requires_confirmation=requires_confirmation,
        )

    def begin_tool_goal(
        self,
        goal: Atom,
        arguments: Mapping[str, object] | None = None,
        *,
        user_text: str | None = None,
    ) -> None:
        """Start deriving a tool call from a symbolic effect and grounded inputs."""
        self._ensure_idle()
        if not isinstance(goal, Atom):
            raise TypeError("A tool goal must be an Atom.")
        if user_text is not None:
            self.append_user_turn(user_text)

        self._pending_goals = ()
        self._pending_goal_index = 0
        self._last_tool_result = None
        self._set_goal_arguments({} if arguments is None else arguments)
        self._tool_status = None
        self._tool_missing_arguments = ()
        self._tool_name = None
        self._tool_alternatives = ()
        self._generated = []
        self._response_type = "tool_call"
        self._continuation = create_continuation(self._continuation_backend,
            Expression("ToolCallReady", (goal.predicate, *goal.arguments)),
            (),
            knowledge=self.knowledge,
            stream=self.stream,
            rule_provider=self._conversation_rules_for,
        )
        self._last_status = "ready"

    def dispatch_tools(self) -> tuple[ToolResult, ...]:
        """Execute completed calls and retain the structured result for planning."""
        if self._continuation is not None:
            raise RuntimeError("Finish assistant generation before dispatching tools.")
        results = self.tools.dispatch(self.stream)
        if results:
            self._last_tool_result = results[-1]
        return results

    def continue_tool_sequence(self) -> ConversationGeneration | None:
        """Generate the next planned action using the preceding tool result."""
        self._ensure_idle()
        next_index = self._pending_goal_index + 1
        if next_index >= len(self._pending_goals):
            return None
        if self._last_tool_result is None:
            raise RuntimeError("A sequential action requires a preceding tool result.")
        if (
            isinstance(self._last_tool_result.value, Mapping)
            and self._last_tool_result.value.get("status") == "error"
        ):
            return None

        goal = self._pending_goals[next_index]
        goal_atom = self._goal_atom(goal)
        goal_arguments = {
            key: value
            for key, value in goal.items()
            if key not in {"kind", "arguments"}
        }
        nested_arguments = goal.get("arguments")
        if isinstance(nested_arguments, Mapping):
            nested_arguments = dict(nested_arguments)
            container = nested_arguments.pop("container", None)
            if isinstance(container, Mapping) and container.get("kind") == "previous_tool_result":
                result_value = self._last_tool_result.value
                base_path = result_value.get("path") if isinstance(result_value, Mapping) else None
                child_path = nested_arguments.get("path")
                if not isinstance(base_path, str) or not base_path or not isinstance(child_path, str) or not child_path:
                    raise RuntimeError("The preceding tool result cannot ground the requested container path.")
                if goal.get("kind") == "file_read" and isinstance(result_value, Mapping):
                    entries = result_value.get("entries")
                    if isinstance(entries, list):
                        first_component = Path(child_path).parts[0] if Path(child_path).parts else ""
                        inspected_file = any(
                            isinstance(entry, Mapping)
                            and entry.get("name") == first_component
                            and entry.get("type") == "file"
                            for entry in entries
                        )
                        if not inspected_file:
                            raise RuntimeError(
                                f"The requested file {first_component!r} was not present in the inspected directory."
                            )
                nested_arguments["path"] = f"{base_path.rstrip('/')}/{child_path.lstrip('/')}"
            goal_arguments.update(nested_arguments)

        self._pending_goal_index = next_index
        self._set_goal_arguments(goal_arguments)
        self._tool_status = None
        self._tool_missing_arguments = ()
        self._tool_name = None
        self._tool_alternatives = ()
        self._generated = []
        self._response_type = "tool_call"
        self._continuation = create_continuation(self._continuation_backend,
            Expression("ToolCallReady", (goal_atom.predicate, *goal_atom.arguments)),
            (),
            knowledge=self.knowledge,
            stream=self.stream,
            rule_provider=self._conversation_rules_for,
        )
        self._last_status = "ready"
        return self.generate_response()

    def respond_to_tool_results(self) -> ConversationGeneration:
        """Generate a user-facing response from results appended by the executor."""
        self._ensure_idle()
        if "<tool_result>" not in self.stream.values():
            raise RuntimeError("There are no tool results to respond to.")
        self._pending_goals = ()
        self._pending_goal_index = 0
        self._generated = []
        self._response_type = "tool_result"
        self._continuation = create_continuation(self._continuation_backend,
            Expression("ToolResultResponse"),
            (),
            knowledge=self.knowledge,
            stream=self.stream,
            rule_provider=self._conversation_rules_for,
        )
        self._last_status = "ready"
        return self.generate_response()

    def reset(self) -> None:
        """Clear conversation and mutable reasoning state while preserving tools."""
        self.stream = TokenStream()
        self.knowledge = InferenceEngine(stream=self.stream)
        self.tools.bind_knowledge(self.knowledge)
        self._publish_tool_catalog_capabilities()
        self.language = SymbolicLanguageContinuation(
            self._language_knowledge,
            inference=self.knowledge,
            continuation_backend=self._continuation_backend,
        )
        self.dialogue = DialoguePlanner(self.language)
        self._continuation = None
        self._generated = []
        self._response_type = None
        self._last_status = "idle"
        self.last_plan = None
        self._pending_goals = ()
        self._pending_goal_index = 0
        self._last_tool_result = None
        self._tool_status = None
        self._tool_missing_arguments = ()
        self._tool_name = None
        self._tool_alternatives = ()

    def _prepare(
        self,
        candidates: tuple[tuple[str, ...], ...],
        *,
        include_assistant_marker: bool,
    ) -> None:
        self._generated = []
        self._continuation = None
        unique = tuple(dict.fromkeys(candidate for candidate in candidates if candidate))
        if not unique:
            self._last_status = "blocked"
            return

        goal = Expression("AssistantTurn")
        rules = []
        for index, candidate in enumerate(unique):
            output = (
                ("<assistant>",) if include_assistant_marker else ()
            ) + candidate + ("</turn>",)
            rules.append(SequenceRewriteRule(
                f"surface-realization-{index}",
                goal,
                tuple(Terminal(symbol) for symbol in output),
            ))

        self._continuation = create_continuation(self._continuation_backend, goal, rules, stream=self.stream)
        self._last_status = "ready"

    def _conversation_rules_for(
        self,
        expression: Expression,
    ) -> tuple[SequenceRewriteRule, ...]:
        """Interpret and expand conversation or tool output in the shared kernel."""
        if expression.name in {"LanguageResponse", "LanguageSymbol"}:
            return self.language.generation_rules_for(expression)
        if expression.name == "ClarificationResponse":
            return self._clarification_rules_for(expression)
        if expression.name == "ToolUnavailableResponse":
            return self._tool_unavailable_rules_for(expression)
        if expression.name == "ToolResultResponse":
            return self._tool_result_rules_for(expression)
        if expression.name == "ToolCallReady":
            return self._tool_call_rules_for(expression)
        if expression.name == "ToolArgumentSequence":
            return self._tool_argument_sequence_rules_for(expression)
        if expression.name == "ToolArgumentName":
            return self._tool_argument_name_rules_for(expression)
        if expression.name == "ToolArgumentValue":
            return self._tool_argument_value_rules_for(expression)
        if expression != Expression("ConversationResponse"):
            return ()

        if self.last_plan is None:
            self.last_plan = self.dialogue.plan(self._latest_user_turn_text())

        plan = self.last_plan
        if self._is_silent_confirmation(plan):
            self._response_type = "suppressed"
            return (
                SequenceRewriteRule(
                    "silent-declarative-turn",
                    expression,
                    (),
                ),
            )

        goal = plan.goals[0] if plan.goals else plan.goal
        if goal is not None:
            if plan.goals:
                self._pending_goals = plan.goals
                self._pending_goal_index = 0
                self._last_tool_result = None
            goal_atom = self._goal_atom(goal)
            goal_arguments = {
                key: value
                for key, value in goal.items()
                if key not in {"kind", "arguments"}
            }
            nested_arguments = goal.get("arguments")
            if isinstance(nested_arguments, Mapping):
                goal_arguments.update(nested_arguments)
            self._set_goal_arguments(goal_arguments)
            self._response_type = "tool_call"
            return (
                SequenceRewriteRule(
                    "interpret-goal-for-tool-generation",
                    expression,
                    (
                        Expression(
                            "ToolCallReady",
                            (goal_atom.predicate, *goal_atom.arguments),
                        ),
                    ),
                ),
            )

        response_plan = plan
        self._response_type = response_plan.response_type
        if response_plan.response_meaning is not None:
            serialized = json.dumps(
                response_plan.response_meaning,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            return (
                SequenceRewriteRule(
                    "interpret-then-generate-language-response",
                    expression,
                    (Expression("LanguageResponse", (serialized,)),),
                ),
            )

        candidates = self._response_candidates(response_plan)
        if candidates:
            rules = []
            for index, candidate in enumerate(candidates):
                output = (
                    Terminal("<assistant>"),
                    *(Terminal(symbol) for symbol in candidate),
                    Terminal("</turn>"),
                )
                rules.append(
                    SequenceRewriteRule(
                        f"grounded-answer-{index}",
                        expression,
                        output,
                    )
                )
            return tuple(rules)

        unknown = self.dialogue._unknown_plan(response_plan.meanings)
        if unknown.response_meaning is not None:
            serialized = json.dumps(
                unknown.response_meaning,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            self._response_type = unknown.response_type
            return (
                SequenceRewriteRule(
                    "unknown-response",
                    expression,
                    (Expression("LanguageResponse", (serialized,)),),
                ),
            )

        return ()

    def _tool_call_rules_for(
        self,
        expression: Expression,
    ) -> tuple[SequenceRewriteRule, ...]:
        """Select a capability and begin a token-by-token tool-call derivation."""
        if not expression.arguments or not isinstance(expression.arguments[0], str):
            return ()

        predicate = expression.arguments[0]
        goal_arguments = expression.arguments[1:]
        if any(not isinstance(argument, str) for argument in goal_arguments):
            return ()

        effect_query = Atom(
            "tool_effect",
            ("?tool", predicate, *goal_arguments),
        )
        matches = self.knowledge.query_atom(effect_query)
        tool_names = tuple(dict.fromkeys(answer["?tool"] for answer in matches))
        executable_tools = tuple(
            name for name in tool_names
            if self.knowledge.query_atom(Atom("tool_available", (name,)))
        )
        if executable_tools:
            tool_names = executable_tools
        if not tool_names:
            self._tool_status = "no_matching_tool"
            unknown = self.dialogue._unknown_plan(())
            if unknown.response_meaning is None:
                return ()
            serialized = json.dumps(
                unknown.response_meaning,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            return (
                SequenceRewriteRule(
                    "unsupported-tool-goal",
                    expression,
                    (Expression("LanguageResponse", (serialized,)),),
                ),
            )

        if len(tool_names) > 1:
            self._tool_status = "ambiguous"
            self._tool_alternatives = tool_names
            return ()

        tool_name = tool_names[0]
        self._tool_name = tool_name
        parameters = self._ordered_tool_parameters(tool_name)
        missing = tuple(
            field_name
            for field_name, requirement in parameters
            if requirement == "required"
            and not self._tool_parameter_is_available(
                tool_name,
                field_name,
                goal_arguments,
            )
        )
        if missing:
            self._tool_status = "needs_input"
            self._tool_missing_arguments = missing
            self._response_type = "clarification"
            return (
                SequenceRewriteRule(
                    "clarify-missing-required-parameter",
                    expression,
                    (Expression("ClarificationResponse", (missing[0],)),),
                ),
            )

        if not self.knowledge.query_atom(Atom("tool_available", (tool_name,))):
            self._tool_status = "unavailable"
            self._response_type = "tool_unavailable"
            return (
                SequenceRewriteRule(
                    "report-unavailable-tool-executor",
                    expression,
                    (Expression("ToolUnavailableResponse", (tool_name,)),),
                ),
            )

        if self.knowledge.query_atom(
            Atom("tool_requires_confirmation", (tool_name, "true"))
        ):
            self._tool_status = "needs_confirmation"
            return ()

        self._response_type = "tool_call"
        return (
            SequenceRewriteRule(
                f"begin-{tool_name}-call",
                expression,
                (
                    Terminal("<assistant>"),
                    Terminal("<tool_call>"),
                    Terminal(tool_name),
                    Terminal("("),
                    Expression("ToolArgumentSequence", (tool_name, "0", *goal_arguments)),
                    Terminal(")"),
                    Terminal("</tool_call>"),
                    Terminal("</turn>"),
                ),
            ),
        )

    def _ordered_tool_parameters(
        self,
        tool_name: str,
    ) -> tuple[tuple[str, str], ...]:
        """Return required fields first, then optional fields, in stable name order."""
        parameters = self.knowledge.query_atom(
            Atom("tool_parameter", (tool_name, "?field", "?requirement"))
        )
        ordered = {
            (answer["?field"], answer["?requirement"])
            for answer in parameters
        }
        return tuple(sorted(
            ordered,
            key=lambda parameter: (
                parameter[1] != "required",
                parameter[0],
            ),
        ))

    def _tool_parameter_source(self, tool_name: str, field_name: str) -> str:
        sources = self.knowledge.query_atom(
            Atom("tool_parameter_source", (tool_name, field_name, "?source"))
        )
        return sources[0]["?source"] if sources else field_name

    def _tool_parameter_is_available(
        self,
        tool_name: str,
        field_name: str,
        goal_arguments: tuple[str, ...],
    ) -> bool:
        """Check argument provenance without materializing its value."""
        source = self._tool_parameter_source(tool_name, field_name)
        supplied = self.knowledge.query_atom(
            Atom("goal_argument", (source, "?json_value"))
        )
        if supplied:
            return True

        defaults = self.knowledge.query_atom(
            Atom("tool_parameter_default", (tool_name, field_name, "?default"))
        )
        if defaults:
            return True

        fallbacks = self.knowledge.query_atom(
            Atom(
                "tool_parameter_fallback",
                (tool_name, field_name, "?strategy", "?prefix", "?suffix"),
            )
        )
        for fallback in fallbacks:
            strategy = fallback["?strategy"]
            prefix = fallback["?prefix"]
            suffix = fallback["?suffix"]
            if strategy != "resource_name" or not goal_arguments:
                continue
            resource = goal_arguments[-1].casefold()
            resource_name = "_".join(
                part for part in resource.replace("-", " ").split()
                if part.isalnum()
            )
            if resource_name and isinstance(prefix, str) and isinstance(suffix, str):
                return True
        return False

    def _resolve_tool_parameter(
        self,
        tool_name: str,
        field_name: str,
        goal_arguments: tuple[str, ...],
    ) -> tuple[str, str | None]:
        """Resolve exactly one argument to a JSON scalar token when it is requested."""
        source = self._tool_parameter_source(tool_name, field_name)
        supplied = self.knowledge.query_atom(
            Atom("goal_argument", (source, "?json_value"))
        )
        if supplied:
            encoded = supplied[0]["?json_value"]
            try:
                value = json.loads(encoded)
            except (TypeError, json.JSONDecodeError):
                return "invalid", None
            return "available", json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )

        defaults = self.knowledge.query_atom(
            Atom("tool_parameter_default", (tool_name, field_name, "?default"))
        )
        if defaults:
            encoded = defaults[0]["?default"]
            try:
                value = json.loads(encoded)
            except (TypeError, json.JSONDecodeError):
                return "invalid", None
            return "available", json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )

        fallbacks = self.knowledge.query_atom(
            Atom(
                "tool_parameter_fallback",
                (tool_name, field_name, "?strategy", "?prefix", "?suffix"),
            )
        )
        for fallback in fallbacks:
            if fallback["?strategy"] != "resource_name" or not goal_arguments:
                continue
            resource = goal_arguments[-1].casefold()
            resource_name = "_".join(
                part for part in resource.replace("-", " ").split()
                if part.isalnum()
            )
            if resource_name:
                value = f"{fallback['?prefix']}{resource_name}{fallback['?suffix']}"
                return "available", json.dumps(value, ensure_ascii=False)
        return "missing", None

    def _tool_argument_sequence_rules_for(
        self,
        expression: Expression,
    ) -> tuple[SequenceRewriteRule, ...]:
        """Generate function-style arguments in order through the shared continuation."""
        if len(expression.arguments) < 2:
            return ()
        tool_name, raw_index = expression.arguments[:2]
        goal_arguments = expression.arguments[2:]
        if (
            not isinstance(tool_name, str)
            or not isinstance(raw_index, str)
            or any(not isinstance(argument, str) for argument in goal_arguments)
        ):
            return ()
        try:
            index = int(raw_index)
        except ValueError:
            return ()
        if index < 0:
            return ()

        parameters = self._ordered_tool_parameters(tool_name)
        if index == len(parameters):
            return (
                SequenceRewriteRule(
                    "finish-tool-argument-sequence",
                    expression,
                    (),
                ),
            )
        if index > len(parameters):
            return ()

        field_name, requirement = parameters[index]
        if not self._tool_parameter_is_available(tool_name, field_name, goal_arguments):
            if requirement == "required":
                self._tool_status = "invalid_arguments"
                return ()
            return (
                SequenceRewriteRule(
                    "omit-unavailable-optional-argument",
                    expression,
                    (
                        Expression(
                            "ToolArgumentSequence",
                            (tool_name, str(index + 1), *goal_arguments),
                        ),
                    ),
                ),
            )

        has_previous_argument = any(
            self._tool_parameter_is_available(tool_name, previous_field, goal_arguments)
            for previous_field, _ in parameters[:index]
        )
        separators = (Terminal(","),) if has_previous_argument else ()
        return (
            SequenceRewriteRule(
                f"generate-function-argument-{field_name}",
                expression,
                (
                    *separators,
                    Expression("ToolArgumentName", (tool_name, str(index), *goal_arguments)),
                    Terminal("="),
                    Expression("ToolArgumentValue", (tool_name, field_name, *goal_arguments)),
                    Expression(
                        "ToolArgumentSequence",
                        (tool_name, str(index + 1), *goal_arguments),
                    ),
                ),
            ),
        )

    def _tool_argument_name_rules_for(
        self,
        expression: Expression,
    ) -> tuple[SequenceRewriteRule, ...]:
        """Generate the current argument's field name as its own next token."""
        if len(expression.arguments) < 2:
            return ()
        tool_name, raw_index = expression.arguments[:2]
        if not isinstance(tool_name, str) or not isinstance(raw_index, str):
            return ()
        try:
            index = int(raw_index)
        except ValueError:
            return ()
        parameters = self._ordered_tool_parameters(tool_name)
        if index < 0 or index >= len(parameters):
            return ()
        field_name = parameters[index][0]
        return (
            SequenceRewriteRule(
                f"emit-argument-name-{field_name}",
                expression,
                (Terminal(field_name),),
            ),
        )

    @staticmethod
    def _json_value_terminals(encoded: str) -> tuple[Terminal, ...]:
        """Split compact JSON into symbols while preserving exact whitespace."""
        normalized: list[str] = []
        index = 0
        while index < len(encoded):
            character = encoded[index]
            if character == " ":
                end = index + 1
                while end < len(encoded) and encoded[end] == " ":
                    end += 1
                normalized.append(" ")
                normalized.extend(r"\u0020" for _ in range(end - index - 1))
                index = end
                continue
            if character.isspace():
                normalized.append(f"\\u{ord(character):04x}")
            else:
                normalized.append(character)
            index += 1

        return tuple(
            Terminal(symbol)
            for symbol in "".join(normalized).split(" ")
        )

    def _tool_argument_value_rules_for(
        self,
        expression: Expression,
    ) -> tuple[SequenceRewriteRule, ...]:
        """Resolve the current field only after its name has been emitted."""
        if len(expression.arguments) < 2:
            return ()
        tool_name, field_name = expression.arguments[:2]
        goal_arguments = expression.arguments[2:]
        if (
            not isinstance(tool_name, str)
            or not isinstance(field_name, str)
            or any(not isinstance(argument, str) for argument in goal_arguments)
        ):
            return ()

        status, encoded = self._resolve_tool_parameter(
            tool_name,
            field_name,
            goal_arguments,
        )
        if status != "available" or encoded is None:
            self._tool_status = "invalid_arguments" if status == "invalid" else "blocked"
            return ()
        return (
            SequenceRewriteRule(
                f"emit-argument-value-{field_name}",
                expression,
                self._json_value_terminals(encoded),
            ),
        )

    def _tool_result_rules_for(
        self,
        expression: Expression,
    ) -> tuple[SequenceRewriteRule, ...]:
        """Realize a completed resource-creation result from structured tool output."""
        values = self.stream.values()
        start = max(
            (index for index, value in enumerate(values) if value == "<tool_result>"),
            default=-1,
        )
        if start < 0 or start + 2 >= len(values):
            return ()
        try:
            result = json.loads(values[start + 2])
        except json.JSONDecodeError:
            return ()
        if not isinstance(result, Mapping):
            return ()
        if result.get("status") == "error":
            return (
                SequenceRewriteRule(
                    "report-tool-failure",
                    expression,
                    (
                        Terminal("<assistant>"),
                        Terminal("The"),
                        Terminal("operation"),
                        Terminal("failed"),
                        Terminal("."),
                        Terminal("</turn>"),
                    ),
                ),
            )
        if result.get("status") == "read" and isinstance(result.get("content"), str):
            return (
                SequenceRewriteRule(
                    "report-read-file",
                    expression,
                    (
                        Terminal("<assistant>"),
                        *(Terminal(token.value) for token in tokenize_text(result["content"])),
                        Terminal("</turn>"),
                    ),
                ),
            )
        if result.get("status") == "listed" and isinstance(result.get("entries"), list):
            return (
                SequenceRewriteRule(
                    "report-directory-listing",
                    expression,
                    (
                        Terminal("<assistant>"),
                        Terminal(json.dumps(result["entries"], ensure_ascii=False)),
                        Terminal("</turn>"),
                    ),
                ),
            )
        if result.get("status") != "created" or not isinstance(result.get("path"), str):
            return ()
        return (
            SequenceRewriteRule(
                "report-created-resource",
                expression,
                (
                    Terminal("<assistant>"),
                    Terminal("Created"),
                    Terminal(result["path"]),
                    Terminal("."),
                    Terminal("</turn>"),
                ),
            ),
        )

    def _publish_tool_catalog_capabilities(self) -> None:
        """Publish declared tool effects and schemas as shared symbolic facts."""
        catalog_path = Path(__file__).with_name("tool_catalog.json")
        with catalog_path.open("r", encoding="utf-8") as file:
            catalog = json.load(file)

        if not isinstance(catalog, Mapping) or catalog.get("version") != 1:
            raise ValueError("Invalid tool capability catalog.")
        definitions = catalog.get("tools")
        if not isinstance(definitions, list):
            raise ValueError("The tool capability catalog must contain a tools array.")

        for definition in definitions:
            if not isinstance(definition, Mapping):
                raise ValueError("Tool capability definitions must be mappings.")
            name = definition.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("Tool capability names must be non-empty strings.")

            for effect in definition.get("effects", ()):
                if not isinstance(effect, Mapping):
                    raise ValueError(f"Tool {name} has an invalid effect.")
                predicate = effect.get("kind")
                arguments = tuple(value for key, value in effect.items() if key != "kind")
                if isinstance(predicate, str) and all(isinstance(value, str) for value in arguments):
                    self.knowledge.add_fact_atom(
                        Atom("tool_effect", (name, predicate, *arguments))
                    )

            schema = definition.get("input_schema")
            if not isinstance(schema, Mapping) or schema.get("type") != "object":
                raise ValueError(f"Tool {name} has an invalid input schema.")
            properties = schema.get("properties", {})
            required = schema.get("required", ())
            if not isinstance(properties, Mapping) or not isinstance(required, list):
                raise ValueError(f"Tool {name} has invalid parameter definitions.")

            for field_name, specification in properties.items():
                if not isinstance(field_name, str) or not isinstance(specification, Mapping):
                    raise ValueError(f"Tool {name} has an invalid parameter.")
                requirement = "required" if field_name in required else "optional"
                self.knowledge.add_fact_atom(
                    Atom("tool_parameter", (name, field_name, requirement))
                )
                source = specification.get("from_goal", field_name)
                if isinstance(source, str) and source:
                    self.knowledge.add_fact_atom(
                        Atom("tool_parameter_source", (name, field_name, source))
                    )
                if "default" in specification:
                    encoded = json.dumps(
                        specification["default"], ensure_ascii=False,
                        sort_keys=True, separators=(",", ":"),
                    )
                    self.knowledge.add_fact_atom(
                        Atom("tool_parameter_default", (name, field_name, encoded))
                    )
                fallback = specification.get("fallback")
                if fallback is not None:
                    if not isinstance(fallback, Mapping):
                        raise ValueError(f"Tool {name} has an invalid fallback for {field_name}.")
                    strategy = fallback.get("strategy")
                    prefix = fallback.get("prefix", "")
                    suffix = fallback.get("suffix", "")
                    if not all(isinstance(value, str) for value in (strategy, prefix, suffix)):
                        raise ValueError(f"Tool {name} has an invalid fallback for {field_name}.")
                    self.knowledge.add_fact_atom(
                        Atom(
                            "tool_parameter_fallback",
                            (name, field_name, strategy, prefix, suffix),
                        )
                    )

    @staticmethod
    def _clarification_rules_for(expression: Expression) -> tuple[SequenceRewriteRule, ...]:
        """Realize a generic question for a missing required parameter."""
        if len(expression.arguments) != 1 or not isinstance(expression.arguments[0], str):
            return ()
        field = Variable("field")
        return (
            SequenceRewriteRule(
                "ask-for-required-parameter",
                Expression("ClarificationResponse", (field,)),
                (
                    Terminal("<assistant>"), Terminal("What"), Terminal(field),
                    Terminal("should"), Terminal("I"), Terminal("use"),
                    Terminal("?"), Terminal("</turn>"),
                ),
            ),
        )

    @staticmethod
    def _tool_unavailable_rules_for(expression: Expression) -> tuple[SequenceRewriteRule, ...]:
        """Explain generically when a declared capability lacks an executor."""
        if len(expression.arguments) != 1 or not isinstance(expression.arguments[0], str):
            return ()
        tool = Variable("tool")
        return (
            SequenceRewriteRule(
                "describe-unavailable-tool",
                Expression("ToolUnavailableResponse", (tool,)),
                (
                    Terminal("<assistant>"), Terminal("That"), Terminal("operation"),
                    Terminal("is"), Terminal("not"), Terminal("available"),
                    Terminal("here"), Terminal("."), Terminal("</turn>"),
                ),
            ),
        )

    @staticmethod
    def _goal_atom(goal: Mapping[str, Any]) -> Atom:
        """Convert a declarative effect mapping into a typed symbolic atom."""
        predicate = goal.get("kind")
        if not isinstance(predicate, str) or not predicate:
            raise ValueError("A goal must declare a predicate in its kind field.")
        arguments = tuple(
            value
            for key, value in goal.items()
            if key != "kind" and isinstance(value, str) and value
        )
        return Atom(predicate, arguments)

    def _set_goal_arguments(self, arguments: Mapping[str, object]) -> None:
        """Replace current grounded goal inputs as facts in the shared KB."""
        if not isinstance(arguments, Mapping):
            raise TypeError("Goal arguments must be a mapping.")
        for fact in self.knowledge.facts():
            if fact.predicate == "goal_argument":
                self.knowledge.retract_fact_atom(fact)
        for name, value in arguments.items():
            if (
                not isinstance(name, str)
                or not name
                or any(character.isspace() for character in name)
            ):
                raise ValueError("Goal argument names must be non-empty single tokens.")
            try:
                encoded = json.dumps(
                    value,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"Goal argument {name!r} is not JSON serializable.") from error
            self.knowledge.add_fact_atom(Atom("goal_argument", (name, encoded)))

    def _response_candidates(self, plan: DialoguePlan) -> tuple[tuple[str, ...], ...]:
        """Tokenize only already-grounded fallback answers."""
        sequences: list[tuple[str, ...]] = []
        for answer in plan.answers:
            symbols = tuple(token.value for token in tokenize_text(answer))
            if symbols:
                sequences.append(self._capitalize(symbols))
        return tuple(dict.fromkeys(sequences))

    @staticmethod
    def _capitalize(symbols: tuple[str, ...]) -> tuple[str, ...]:
        text = render(Token(symbol) for symbol in symbols)
        if not text:
            return ()
        text = text[0].upper() + text[1:]
        return tuple(token.value for token in tokenize_text(text))

    @staticmethod
    def _is_silent_confirmation(plan: DialoguePlan) -> bool:
        return (
            plan.response_type == "confirmation"
            and bool(plan.meanings)
            and all(
                meaning.get("ending", {}).get("sentence_type") == "declarative"
                for meaning in plan.meanings
            )
        )

    def _prefix_alternatives(self) -> tuple[str, ...]:
        """Render complete candidate suffixes after the common emitted prefix."""
        emitted = tuple(
            token.value
            for token in self._generated
            if token.value not in {"<assistant>", "</turn>"}
        )
        return tuple(
            render(Token(value) for value in (*emitted, *candidate))
            for candidate in self.language.prefix_candidates
        )

    def _generation_result(
        self,
        status: str,
        alternatives: tuple[str, ...] = (),
    ) -> ConversationGeneration:
        visible = tuple(
            token for token in self._generated
            if token.value not in {"<assistant>", "</turn>"}
        )
        if status == "blocked" and self._tool_status is not None:
            status = self._tool_status
        if status == "complete" and self._response_type == "suppressed":
            status = "suppressed"
        if status == "ambiguous" and self._tool_alternatives:
            alternatives = self._tool_alternatives
        return ConversationGeneration(
            status,
            render(visible),
            tuple(self._generated),
            tuple(alternatives),
            self._response_type,
            self._tool_missing_arguments,
            self._tool_name,
        )

    def _close_halted_turn(self) -> None:
        """Close a partial assistant turn after ambiguity or a generation limit."""
        values = self.stream.values()
        last_user = max(
            (index for index, value in enumerate(values) if value == "<user>"),
            default=-1,
        )
        last_assistant = max(
            (index for index, value in enumerate(values) if value == "<assistant>"),
            default=-1,
        )
        if last_assistant > last_user and values[-1] != "</turn>":
            self.stream.append(Token("</turn>"))
        self._continuation = None

    def _latest_user_turn_text(self) -> str:
        """Read the latest user utterance from the conversation stream itself."""
        values = self.stream.values()
        start = max(
            (index for index, value in enumerate(values) if value == "<user>"),
            default=-1,
        )
        if start < 0:
            raise RuntimeError("The conversation stream contains no user turn.")
        end = next(
            (
                index
                for index in range(start + 1, len(values))
                if values[index] == "</turn>"
            ),
            len(values),
        )
        return render(Token(value) for value in values[start + 1:end])

    def _ensure_idle(self) -> None:
        if self._continuation is not None:
            raise RuntimeError("Finish the current assistant continuation first.")

    @staticmethod
    def _validate_user_text(text: str) -> None:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("A user turn must contain text.")
        if any(
            token.value.startswith("<") and token.value.endswith(">")
            for token in tokenize(text)
        ):
            raise ValueError("User text cannot contain protocol markers.")
