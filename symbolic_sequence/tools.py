"""Detect and execute completed tool-call markers inside generated text."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
import base64
import json
from pathlib import Path

from .inference import Atom, InferenceEngine
from .stream import TokenStream
from .tokens import Token


class ToolCallError(ValueError):
    """Raised when a generated tool call is invalid or cannot be executed."""


@dataclass(frozen=True, slots=True)
class ToolResult:
    name: str
    value: object


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    handler: Callable[[dict[str, object]], object]
    required_fields: frozenset[str]
    allowed_fields: frozenset[str]
    effects: tuple[Atom, ...] = ()
    argument_sources: tuple[tuple[str, str], ...] = ()
    defaults: tuple[tuple[str, object], ...] = ()
    requires_confirmation: bool = True


class ToolRegistry:
    """Environmental executor whose declarative capabilities live in inference."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._knowledge: InferenceEngine | None = None
        self._processed_starts: set[tuple[int, int]] = set()

    def bind_knowledge(self, knowledge: InferenceEngine) -> None:
        """Publish registered tool capabilities into the model's shared KB."""
        if not isinstance(knowledge, InferenceEngine):
            raise TypeError("Tool knowledge must be an InferenceEngine.")
        self._knowledge = knowledge
        for tool in self._tools.values():
            self._publish_tool(tool)

    def register(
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
        if not name or any(character.isspace() for character in name):
            raise ValueError("Tool names must be non-empty single tokens.")
        if name in self._tools:
            raise ValueError(f"Tool is already registered: {name}")
        if not callable(handler):
            raise TypeError("A tool handler must be callable.")
        if not isinstance(requires_confirmation, bool):
            raise TypeError("Confirmation requirement must be boolean.")

        required = frozenset(required_fields)
        allowed = frozenset(allowed_fields)
        if not required.issubset(allowed):
            raise ValueError("Required fields must be included in allowed fields.")
        if any(not isinstance(field_name, str) or not field_name for field_name in allowed):
            raise ValueError("Tool fields must be non-empty strings.")

        effect_facts = tuple(effects)
        if any(not isinstance(effect, Atom) for effect in effect_facts):
            raise TypeError("Tool effects must be Atom instances.")

        sources = dict(argument_sources or {})
        if any(
            field_name not in allowed
            or not isinstance(source, str)
            or not source
            or any(character.isspace() for character in source)
            for field_name, source in sources.items()
        ):
            raise ValueError("Tool argument sources must map allowed fields to symbolic names.")

        default_values = dict(defaults or {})
        if not set(default_values).issubset(allowed):
            raise ValueError("Tool defaults must refer to allowed fields.")
        for value in default_values.values():
            try:
                json.dumps(value, ensure_ascii=False)
            except (TypeError, ValueError) as error:
                raise ValueError("Tool defaults must be JSON serializable.") from error

        tool = Tool(
            name,
            handler,
            required,
            allowed,
            effect_facts,
            tuple(sorted(sources.items())),
            tuple(sorted(default_values.items())),
            requires_confirmation,
        )
        self._tools[name] = tool
        self._publish_tool(tool)

    def _publish_tool(self, tool: Tool) -> None:
        """Represent execution capabilities and schemas as ordinary symbolic facts."""
        if self._knowledge is None:
            return

        knowledge = self._knowledge
        knowledge.add_fact_atom(Atom("tool_available", (tool.name,)))
        knowledge.add_fact_atom(
            Atom("tool_requires_confirmation", (
                tool.name,
                "true" if tool.requires_confirmation else "false",
            ))
        )

        for effect in tool.effects:
            knowledge.add_fact_atom(
                Atom("tool_effect", (tool.name, effect.predicate, *effect.arguments))
            )

        sources = dict(tool.argument_sources)
        defaults = dict(tool.defaults)
        for field_name in sorted(tool.allowed_fields):
            knowledge.add_fact_atom(
                Atom(
                    "tool_parameter",
                    (
                        tool.name,
                        field_name,
                        "required" if field_name in tool.required_fields else "optional",
                    ),
                )
            )
            source = sources.get(field_name, field_name)
            knowledge.add_fact_atom(
                Atom("tool_parameter_source", (tool.name, field_name, source))
            )
            if field_name in defaults:
                knowledge.add_fact_atom(
                    Atom(
                        "tool_parameter_default",
                        (
                            tool.name,
                            field_name,
                            json.dumps(
                                defaults[field_name],
                                ensure_ascii=False,
                                sort_keys=True,
                                separators=(",", ":"),
                            ),
                        ),
                    )
                )

    def dispatch(self, stream: TokenStream) -> tuple[ToolResult, ...]:
        """Execute only complete calls emitted in assistant turns."""
        original_length = len(stream)
        results: list[ToolResult] = []
        in_assistant_turn = False
        index = 0

        while index < original_length:
            value = stream[index].value

            if value == "<assistant>":
                in_assistant_turn = True
                index += 1
                continue
            if value == "<user>" or value == "</turn>":
                in_assistant_turn = False
                index += 1
                continue
            if value != "<tool_call>" or not in_assistant_turn:
                index += 1
                continue

            start = index
            end = self._find_end(stream, index + 1, original_length)
            if end is None:
                break
            processed_key = (id(stream), start)
            if processed_key in self._processed_starts:
                index = end + 1
                continue

            try:
                result = self._execute(stream, index + 1, end)
            except ToolCallError as error:
                call_values = [stream[position].value for position in range(index + 1, end)]
                failed_name = call_values[0] if call_values else "unknown"
                result = ToolResult(
                    failed_name,
                    {"status": "error", "error": str(error)},
                )
            self._processed_starts.add(processed_key)
            results.append(result)
            payload = json.dumps(
                result.value,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            stream.append_many((
                Token("<tool_result>"),
                Token(result.name),
                Token(payload),
                Token("</tool_result>"),
            ))
            index = end + 1

        return tuple(results)

    @staticmethod
    def _find_end(
        stream: TokenStream,
        start: int,
        limit: int,
    ) -> int | None:
        for index in range(start, limit):
            value = stream[index].value
            if value == "</tool_call>":
                return index
            if value in {"<assistant>", "<user>", "</turn>"}:
                return None
        return None

    def _execute(
        self,
        stream: TokenStream,
        start: int,
        end: int,
    ) -> ToolResult:
        values = [stream[index].value for index in range(start, end)]
        if not values:
            raise ToolCallError("A tool call needs a name.")

        name = values[0]
        tool = self._tools.get(name)
        if tool is None:
            raise ToolCallError(f"Unknown tool: {name}")

        if len(values) == 1:
            arguments: dict[str, object] = {}
        elif values[1] == "(":
            arguments = self._parse_function_arguments(name, values[2:])
        else:
            arguments = self._parse_legacy_arguments(name, values[1:])

        supplied = frozenset(arguments)
        missing = tool.required_fields - supplied
        unexpected = supplied - tool.allowed_fields
        if missing:
            raise ToolCallError(
                f"Missing required fields for {name}: {', '.join(sorted(missing))}"
            )
        if unexpected:
            raise ToolCallError(
                f"Unexpected fields for {name}: {', '.join(sorted(unexpected))}"
            )

        try:
            value = tool.handler(arguments)
            json.dumps(value, ensure_ascii=False)
        except Exception as error:
            raise ToolCallError(f"Tool {name} failed: {error}") from error

        return ToolResult(name, value)

    @staticmethod
    def _parse_function_arguments(
        name: str,
        values: list[str],
    ) -> dict[str, object]:
        """Parse sequential key/value symbols while respecting JSON string and nesting."""
        if not values or values[-1] != ")":
            raise ToolCallError(f"Malformed argument list for tool {name}: missing ')'.")
        entries = values[:-1]
        if not entries:
            return {}

        arguments: dict[str, object] = {}
        index = 0
        while index < len(entries):
            if index + 2 >= len(entries) or entries[index + 1] != "=":
                raise ToolCallError(
                    f"Malformed argument list for tool {name}: expected name = value."
                )

            field_name = entries[index]
            if not field_name:
                raise ToolCallError(f"Invalid argument name for tool {name}.")
            if field_name in arguments:
                raise ToolCallError(f"Duplicate argument for {name}: {field_name}")

            value_start = index + 2
            value_end = value_start
            inside_string = False
            escaped = False
            nesting = 0

            while value_end < len(entries):
                token = entries[value_end]
                if not inside_string and nesting == 0 and token == ",":
                    break

                for character in token:
                    if inside_string:
                        if escaped:
                            escaped = False
                        elif character == "\\":
                            escaped = True
                        elif character == '"':
                            inside_string = False
                    elif character == '"':
                        inside_string = True
                    elif character in "[{":
                        nesting += 1
                    elif character in "]}":
                        nesting -= 1

                value_end += 1

            encoded_value = " ".join(entries[value_start:value_end])
            if not encoded_value:
                raise ToolCallError(
                    f"Malformed argument list for tool {name}: missing value for {field_name}."
                )
            try:
                arguments[field_name] = json.loads(encoded_value)
            except (TypeError, json.JSONDecodeError) as error:
                raise ToolCallError(
                    f"Invalid JSON value for {name}.{field_name}."
                ) from error

            index = value_end
            if index == len(entries):
                break
            if entries[index] != ",":
                raise ToolCallError(
                    f"Malformed argument list for tool {name}: expected ','."
                )
            index += 1
            if index == len(entries):
                raise ToolCallError(
                    f"Malformed argument list for tool {name}: trailing comma."
                )

        return arguments

    @staticmethod
    def _parse_legacy_arguments(
        name: str,
        values: list[str],
    ) -> dict[str, object]:
        """Accept historical JSON-payload calls while new calls use function syntax."""
        try:
            if len(values) == 1 and values[0].startswith("json64_"):
                encoded = values[0][7:]
                padding = "=" * (-len(encoded) % 4)
                payload = base64.urlsafe_b64decode(encoded + padding).decode("utf-8")
            else:
                payload = " ".join(values)
            arguments = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
            raise ToolCallError(f"Invalid JSON for tool {name}.") from error

        if not isinstance(arguments, dict):
            raise ToolCallError("Tool arguments must be a JSON object.")
        return arguments


@dataclass(frozen=True, slots=True)
class ActionPlan:
    """A selected operation and the arguments that can currently be grounded."""

    status: str
    goal: Mapping[str, object]
    tool_name: str | None = None
    tool_description: str | None = None
    arguments: Mapping[str, object] = field(default_factory=dict)
    missing_arguments: tuple[str, ...] = ()
    invalid_arguments: tuple[str, ...] = ()
    candidate_tools: tuple[str, ...] = ()
    requires_confirmation: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return a stable JSON-compatible representation of this plan."""
        return {
            "status": self.status,
            "goal": dict(self.goal),
            "tool": self.tool_name,
            "tool_description": self.tool_description,
            "arguments": dict(self.arguments),
            "missing_arguments": list(self.missing_arguments),
            "invalid_arguments": list(self.invalid_arguments),
            "candidate_tools": list(self.candidate_tools),
            "requires_confirmation": self.requires_confirmation,
        }


class ActionPlanner:
    """Match desired effects to declarative tool capabilities without executing them."""

    def __init__(self, tool_definitions: Iterable[Mapping[str, object]]) -> None:
        self._tools: list[dict[str, object]] = []
        names: set[str] = set()

        for definition in tool_definitions:
            if not isinstance(definition, Mapping):
                raise TypeError("Tool definitions must be mappings.")

            name = definition.get("name")
            effects = definition.get("effects")
            input_schema = definition.get("input_schema")
            if not isinstance(name, str) or not name or any(character.isspace() for character in name):
                raise ValueError("Tool names must be non-empty single tokens.")
            if name in names:
                raise ValueError(f"Tool is already defined: {name}")
            if not isinstance(effects, list) or not effects or not all(
                isinstance(effect, Mapping) for effect in effects
            ):
                raise ValueError(f"Tool {name} must declare at least one effect.")
            if not isinstance(input_schema, Mapping) or input_schema.get("type") != "object":
                raise ValueError(f"Tool {name} must declare an object input schema.")

            properties = input_schema.get("properties", {})
            required = input_schema.get("required", [])
            if not isinstance(properties, Mapping) or not isinstance(required, list):
                raise ValueError(f"Tool {name} has an invalid input schema.")
            if not all(isinstance(field_name, str) for field_name in required):
                raise ValueError(f"Tool {name} has invalid required field names.")
            if not set(required).issubset(properties):
                raise ValueError(f"Tool {name} requires an undeclared input field.")
            if not all(isinstance(specification, Mapping) for specification in properties.values()):
                raise ValueError(f"Tool {name} has an invalid parameter definition.")

            description = definition.get("description", "")
            if not isinstance(description, str):
                raise ValueError(f"Tool {name} has an invalid description.")

            self._tools.append(dict(definition))
            names.add(name)

    @classmethod
    def from_file(cls, path: str | Path) -> ActionPlanner:
        """Load tool descriptions supplied by the surrounding environment."""
        with Path(path).open("r", encoding="utf-8") as file:
            catalog = json.load(file)
        if not isinstance(catalog, Mapping) or catalog.get("version") != 1:
            raise ValueError("Invalid tool catalog.")
        tools = catalog.get("tools")
        if not isinstance(tools, list):
            raise ValueError("The tool catalog must contain a tools array.")
        return cls(tools)

    @classmethod
    def load_default(cls) -> ActionPlanner:
        """Load the experiment's declarative example tool catalog."""
        return cls.from_file(Path(__file__).with_name("tool_catalog.json"))

    def plan(self, goal: Mapping[str, object]) -> ActionPlan:
        """Choose a tool by matching its declared effects to a desired goal."""
        if not isinstance(goal, Mapping):
            raise TypeError("An action goal must be a mapping.")

        matches = [
            tool for tool in self._tools
            if any(self._matches(effect, goal) for effect in tool["effects"])
        ]
        if not matches:
            return ActionPlan("no_matching_tool", dict(goal))
        if len(matches) > 1:
            return ActionPlan(
                "ambiguous",
                dict(goal),
                candidate_tools=tuple(str(tool["name"]) for tool in matches),
            )

        tool = matches[0]
        input_schema = tool["input_schema"]
        properties = input_schema.get("properties", {})
        required = set(input_schema.get("required", []))
        arguments: dict[str, object] = {}
        missing: list[str] = []
        invalid: list[str] = []

        for name, specification in properties.items():
            found = False
            value: object = None
            source = specification.get("from_goal")
            if isinstance(source, str):
                found, value = self._read_goal_value(goal, source)

            if not found and "default" in specification:
                found = True
                value = specification["default"]

            if found:
                expected_type = specification.get("type")
                if not self._matches_type(value, expected_type):
                    invalid.append(name)
                else:
                    arguments[name] = value
            elif name in required:
                missing.append(name)

        requires_confirmation = bool(tool.get("requires_confirmation", False))
        if invalid:
            status = "invalid_arguments"
        elif missing:
            status = "needs_input"
        elif requires_confirmation:
            status = "awaiting_confirmation"
        else:
            status = "ready"

        return ActionPlan(
            status,
            dict(goal),
            tool_name=str(tool["name"]),
            tool_description=str(tool.get("description", "")),
            arguments=arguments,
            missing_arguments=tuple(missing),
            invalid_arguments=tuple(invalid),
            requires_confirmation=requires_confirmation,
        )

    @classmethod
    def _matches(cls, pattern: object, value: object) -> bool:
        """Unify an effect pattern with a goal; mapping patterns may be partial."""
        if isinstance(pattern, Mapping):
            if set(pattern) == {"slot"}:
                return isinstance(pattern.get("slot"), str) and bool(pattern.get("slot"))
            if not isinstance(value, Mapping):
                return False
            return all(
                key in value and cls._matches(expected, value[key])
                for key, expected in pattern.items()
            )
        if isinstance(pattern, list):
            return (
                isinstance(value, list)
                and len(pattern) == len(value)
                and all(cls._matches(expected, value[index]) for index, expected in enumerate(pattern))
            )
        return pattern == value

    @staticmethod
    def _read_goal_value(
        goal: Mapping[str, object],
        source: str,
    ) -> tuple[bool, object]:
        parts = source.split(".")
        if parts and parts[0] == "goal":
            parts = parts[1:]
        current: object = goal
        for part in parts:
            if not isinstance(current, Mapping) or part not in current:
                return False, None
            current = current[part]
        return True, current

    @staticmethod
    def _matches_type(value: object, expected_type: object) -> bool:
        if expected_type is None:
            return True
        if expected_type == "string":
            return isinstance(value, str)
        if expected_type == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if expected_type == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if expected_type == "boolean":
            return isinstance(value, bool)
        if expected_type == "object":
            return isinstance(value, Mapping)
        if expected_type == "array":
            return isinstance(value, list)
        if expected_type == "null":
            return value is None
        return False
