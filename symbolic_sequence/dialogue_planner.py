"""Meaning-directed dialogue planning over static symbolic knowledge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .static_language import SymbolicLanguageContinuation
from .physical_world import PhysicalWorld


@dataclass(frozen=True, slots=True)
class DialoguePlan:
    """A semantic response decision, independent of its surface wording."""

    response_type: str
    meanings: tuple[Mapping[str, Any], ...] = ()
    answers: tuple[str, ...] = ()
    response_meaning: Mapping[str, Any] | None = None
    goal: Mapping[str, Any] | None = None
    goals: tuple[Mapping[str, Any], ...] = ()


@dataclass(slots=True)
class DialogueContext:
    """Temporary role-aware discourse references, separate from static knowledge."""

    salient_subject: str | None = None
    salient_object: str | None = None

    @property
    def salient_entity(self) -> str | None:
        """Compatibility view of the currently salient subject."""
        return self.salient_subject

    def reset(self) -> None:
        self.salient_subject = None
        self.salient_object = None


class DialoguePlanner:
    """Choose responses from parsed meaning, evidence, and temporary context."""

    def __init__(
        self,
        language: SymbolicLanguageContinuation,
        context: DialogueContext | None = None,
    ) -> None:
        if not isinstance(language, SymbolicLanguageContinuation):
            raise TypeError("Dialogue planning requires a symbolic language model.")
        if context is not None and not isinstance(context, DialogueContext):
            raise TypeError("Dialogue context must be a DialogueContext instance.")
        self._language = language
        self._context = context if context is not None else DialogueContext()
        self._physical_world = PhysicalWorld(language.knowledge)

    def reset(self) -> None:
        """Clear temporary discourse references and dynamic physical-state facts."""
        self._context.reset()
        self._physical_world.clear()

    def plan(self, text: str) -> DialoguePlan:
        """Interpret one user turn using temporary discourse reference state."""
        parsed = self._language.parse_text(text)
        if parsed.status in {"empty", "unrecognized", "unsupported"}:
            unresolved_question = self._language.answer_question(text)
            if unresolved_question is not None and unresolved_question.status == "unknown":
                return self._unknown_plan()
            return self._unrecognized_plan()
        if not parsed.meanings:
            return self._unrecognized_plan()

        original_context = DialogueContext(
            self._context.salient_subject,
            self._context.salient_object,
        )
        resolved_values: list[Mapping[str, Any] | None] = []
        for meaning in parsed.meanings:
            self._context.salient_subject = original_context.salient_subject
            self._context.salient_object = original_context.salient_object
            resolved_values.append(self._resolve_references(meaning))
        self._context.salient_subject = original_context.salient_subject
        self._context.salient_object = original_context.salient_object
        meanings = tuple(resolved_values)
        if any(meaning is None for meaning in meanings):
            return (
                self._ambiguous_plan(parsed.meanings)
                if parsed.status == "ambiguous"
                else self._unrecognized_plan(parsed.meanings)
            )
        resolved_meanings = tuple(meaning for meaning in meanings if meaning is not None)

        if parsed.status == "ambiguous":
            evidence = tuple(
                self._language.evaluate_meanings((meaning,)).status
                for meaning in resolved_meanings
            )
            if all(status == "false" for status in evidence):
                return self._negation_plan(resolved_meanings)

            viable = tuple(
                meaning
                for meaning, status in zip(resolved_meanings, evidence)
                if status != "false"
            )
            if len(viable) != 1:
                return self._ambiguous_plan(resolved_meanings)
            resolved_meanings = viable
        meaning = resolved_meanings[0]
        kind = meaning.get("kind")

        if kind == "action_sequence":
            goals = self._action_sequence_goals(meaning)
            if goals is None:
                return self._unknown_plan(resolved_meanings)
            return DialoguePlan("goal_sequence", resolved_meanings, goals=goals)

        self._remember_subject(meaning)

        if kind == "action_request":
            goal = self._language.goal_effect_for_meaning(meaning)
            if goal is None:
                return self._unknown_plan(resolved_meanings)
            return DialoguePlan("goal", resolved_meanings, goal=goal)

        if kind == "property_conjunction":
            return self._apply_property_conjunction(meaning, resolved_meanings)

        if kind == "yes_no_property_conjunction":
            return self._evaluate_property_conjunction_question(meaning, resolved_meanings)

        if kind == "wh_property_conjunction":
            return self._answer_multi_property_question(meaning, resolved_meanings)

        if (
            kind == "wh_question"
            and meaning.get("query_frame") == "contained_object"
            and meaning.get("relation") == "inside"
        ):
            return self._answer_contained_object(meaning)

        if kind == "wh_question" and meaning.get("query_frame") == "quantity_in_container":
            return self._answer_quantity_in_container(meaning)

        if kind == "wh_question" and meaning.get("query_frame") == "prepositional_phrase":
            location_answer = self._answer_physical_location(meaning)
            if location_answer is not None:
                return location_answer

        if kind == "clause":
            verb_phrase = meaning.get("verb_phrase")
            is_negative = (
                isinstance(verb_phrase, Mapping)
                and verb_phrase.get("polarity") == "negative"
            )
            if not is_negative:
                state_effect = self._language.state_effect_for_meaning(meaning)
                if state_effect is not None:
                    effect, slots = state_effect
                    if self._apply_state_effect(effect, slots):
                        return self._confirmation_plan(resolved_meanings)
                    return self._unknown_plan(resolved_meanings)

        if kind == "logical_compound":
            question_status = self._evaluate_question_expression(meaning)
            if question_status == "true":
                return self._confirmation_plan(resolved_meanings)
            if question_status == "false":
                return self._negation_plan(resolved_meanings)
            if question_status == "ambiguous":
                return self._ambiguous_plan(resolved_meanings)
            if question_status == "unknown":
                return self._unknown_plan(resolved_meanings)

        if kind == "logical_compound" and meaning.get("operator") == "and":
            operands = meaning.get("operands")
            if isinstance(operands, (list, tuple)) and operands:
                previous_world_facts = self._physical_world.snapshot()
                applied = True
                for operand in operands:
                    if not isinstance(operand, Mapping) or operand.get("kind") != "clause":
                        applied = False
                        break
                    verb_phrase = operand.get("verb_phrase")
                    if (
                        isinstance(verb_phrase, Mapping)
                        and verb_phrase.get("polarity") == "negative"
                    ):
                        applied = False
                        break
                    state_effect = self._language.state_effect_for_meaning(operand)
                    if state_effect is None or not self._apply_state_effect(*state_effect):
                        applied = False
                        break
                if applied:
                    return self._confirmation_plan(resolved_meanings)
                self._physical_world.restore(previous_world_facts)

        if kind == "yes_no_question":
            state_effect = self._language.state_effect_for_meaning(meaning)
            if state_effect is not None:
                effect, slots = state_effect
                if effect.get("kind") == "set_property":
                    return self._evaluate_state_property_question(effect, slots, resolved_meanings)
                if effect.get("kind") == "assert_containment":
                    location_answer = self._evaluate_location_question(effect, slots, resolved_meanings)
                    if location_answer is not None:
                        return location_answer

        if kind == "wh_question":
            result = self._language.answer_question_meaning(meaning)
            if result.status == "unknown":
                return self._unknown_plan(resolved_meanings)
            if result.status == "ambiguous":
                return self._ambiguous_plan(resolved_meanings, result.answers)
            if result.status == "complete":
                return DialoguePlan("answer", resolved_meanings, result.answers)
            return self._unrecognized_plan(resolved_meanings)

        if kind in {"clause", "yes_no_question", "logical_compound"}:
            truth = self._language.evaluate_meanings(resolved_meanings)
            if truth.status == "true":
                plan = self._confirmation_plan(resolved_meanings)
            elif truth.status == "false":
                plan = self._negation_plan(resolved_meanings)
            elif truth.status == "ambiguous":
                plan = self._ambiguous_plan(resolved_meanings)
            else:
                plan = self._unknown_plan(resolved_meanings)
            return plan

        return self._unrecognized_plan(resolved_meanings)

    def _action_sequence_goals(
        self,
        meaning: Mapping[str, Any],
    ) -> tuple[Mapping[str, Any], ...] | None:
        """Flatten a recursively composed action sequence into ordered goals."""
        operands = meaning.get("operands")
        if not isinstance(operands, list) or not operands:
            return None

        goals: list[Mapping[str, Any]] = []
        for operand in operands:
            if not isinstance(operand, Mapping):
                return None
            if operand.get("kind") == "action_sequence":
                nested_goals = self._action_sequence_goals(operand)
                if nested_goals is None:
                    return None
                goals.extend(nested_goals)
                continue
            goal = self._language.goal_effect_for_meaning(operand)
            if goal is None:
                return None
            goals.append(goal)

        return tuple(goals) if goals else None

    def _answer_multi_property_question(
        self,
        meaning: Mapping[str, Any],
        meanings: tuple[Mapping[str, Any], ...],
    ) -> DialoguePlan:
        subject = meaning.get("subject")
        entity = self._slot_value({"subject": subject}, "subject")
        tense = meaning.get("tense")
        properties = self._flatten_property_nouns(meaning.get("properties"))
        if entity is None or not isinstance(tense, str) or len(properties) < 2:
            return self._unknown_plan(meanings)

        adjectives: list[Mapping[str, str]] = []
        for property_name in properties:
            value = self._physical_world.property_value(entity, property_name)
            if value is None:
                return self._unknown_plan(meanings)
            adjectives.append({"value": value, "property": property_name})

        adjective_tree: Mapping[str, Any] = adjectives[-1]
        for adjective in reversed(adjectives[:-1]):
            adjective_tree = {
                "kind": "adjective_conjunction",
                "left": adjective,
                "right": adjective_tree,
            }

        answer_meaning = {
            "kind": "property_conjunction",
            "subject": {
                "kind": "entity",
                "value": entity,
                "definiteness": "definite",
            },
            "tense": tense,
            "adjectives": adjective_tree,
            "ending": {
                "kind": "terminal_punctuation",
                "mark": ".",
                "sentence_type": "declarative",
            },
        }
        return DialoguePlan("answer", meanings, response_meaning=answer_meaning)

    def _evaluate_question_expression(self, meaning: Any) -> str | None:
        if not isinstance(meaning, Mapping):
            return None

        kind = meaning.get("kind")
        if kind == "yes_no_question":
            state_effect = self._language.state_effect_for_meaning(meaning)
            result = None
            if state_effect is not None:
                effect, slots = state_effect
                if effect.get("kind") == "set_property":
                    result = self._evaluate_state_property_question(effect, slots, (meaning,))
                elif effect.get("kind") == "assert_containment":
                    result = self._evaluate_location_question(effect, slots, (meaning,))

            if result is not None:
                if result.response_type == "confirmation":
                    return "true"
                if result.response_type == "negation":
                    return "false"
                if result.response_type == "ambiguous":
                    return "ambiguous"
                return "unknown"

            truth = self._language.evaluate_meanings((meaning,))
            return truth.status

        if kind != "logical_compound":
            return None
        operator = meaning.get("operator")
        operands = meaning.get("operands")
        if operator not in {"and", "or"} or not isinstance(operands, list) or not operands:
            return None

        statuses = tuple(self._evaluate_question_expression(operand) for operand in operands)
        if any(status is None for status in statuses):
            return None

        if operator == "and":
            if "false" in statuses:
                return "false"
            if "ambiguous" in statuses:
                return "ambiguous"
            if "unknown" in statuses:
                return "unknown"
            return "true"

        if "true" in statuses:
            return "true"
        if "ambiguous" in statuses:
            return "ambiguous"
        if "unknown" in statuses:
            return "unknown"
        return "false"

    @classmethod
    def _flatten_property_nouns(cls, meaning: Any) -> tuple[str, ...]:
        if not isinstance(meaning, Mapping):
            return ()
        if meaning.get("kind") == "property_noun_conjunction":
            return (
                *cls._flatten_property_nouns(meaning.get("left")),
                *cls._flatten_property_nouns(meaning.get("right")),
            )
        property_name = meaning.get("property")
        if isinstance(property_name, str) and property_name:
            return (property_name,)
        return ()

    def _evaluate_property_conjunction_question(
        self,
        meaning: Mapping[str, Any],
        meanings: tuple[Mapping[str, Any], ...],
    ) -> DialoguePlan:
        subject = meaning.get("subject")
        tense = meaning.get("tense")
        adjectives = self._flatten_property_adjectives(meaning.get("adjectives"))
        if (
            not isinstance(subject, Mapping)
            or not isinstance(subject.get("value"), str)
            or not subject.get("value")
            or not isinstance(tense, str)
            or not adjectives
        ):
            return self._unknown_plan(meanings)

        for adjective in adjectives:
            clause = {
                "kind": "clause",
                "subject": subject,
                "verb_phrase": {
                    "kind": "verb_phrase",
                    "lemma": "be",
                    "tense": tense,
                    "complement": {
                        "kind": "adjective",
                        "value": adjective["value"],
                        "property": adjective["property"],
                    },
                },
            }
            state_effect = self._language.state_effect_for_meaning(clause)
            if state_effect is None:
                return self._unknown_plan(meanings)
            effect, slots = state_effect
            result = self._evaluate_state_property_question(effect, slots, (clause,))
            if result.response_type == "negation":
                return self._negation_plan(meanings)
            if result.response_type != "confirmation":
                return self._unknown_plan(meanings)

        return self._confirmation_plan(meanings)

    def _apply_property_conjunction(
        self,
        meaning: Mapping[str, Any],
        meanings: tuple[Mapping[str, Any], ...],
    ) -> DialoguePlan:
        subject = meaning.get("subject")
        tense = meaning.get("tense")
        adjectives = self._flatten_property_adjectives(meaning.get("adjectives"))
        if (
            not isinstance(subject, Mapping)
            or not isinstance(subject.get("value"), str)
            or not subject.get("value")
            or not isinstance(tense, str)
            or not adjectives
        ):
            return self._unknown_plan(meanings)

        previous_world_facts = self._physical_world.snapshot()
        for adjective in adjectives:
            clause = {
                "kind": "clause",
                "subject": subject,
                "verb_phrase": {
                    "kind": "verb_phrase",
                    "lemma": "be",
                    "tense": tense,
                    "complement": {
                        "kind": "adjective",
                        "value": adjective["value"],
                        "property": adjective["property"],
                    },
                },
            }
            state_effect = self._language.state_effect_for_meaning(clause)
            if state_effect is None or not self._apply_state_effect(*state_effect):
                self._physical_world.restore(previous_world_facts)
                return self._unknown_plan(meanings)

        return self._confirmation_plan(meanings)

    @classmethod
    def _flatten_property_adjectives(
        cls,
        meaning: Any,
    ) -> tuple[Mapping[str, Any], ...]:
        if not isinstance(meaning, Mapping):
            return ()
        if meaning.get("kind") == "adjective_conjunction":
            return (
                *cls._flatten_property_adjectives(meaning.get("left")),
                *cls._flatten_property_adjectives(meaning.get("right")),
            )
        if (
            isinstance(meaning.get("value"), str)
            and meaning.get("value")
            and isinstance(meaning.get("property"), str)
            and meaning.get("property")
        ):
            return (meaning,)
        return ()

    def _apply_state_effect(
        self,
        effect: Mapping[str, Any],
        slots: Mapping[str, Any],
    ) -> bool:
        """Apply a declaratively selected physical-world operation."""
        effect_kind = effect.get("kind")
        if effect_kind == "assert_containment":
            container = self._slot_value(slots, effect.get("container_slot"))
            item = self._slot_value(slots, effect.get("item_slot"))
            if container is None or item is None:
                return False
            return self._physical_world.contain(container, item)

        if effect_kind == "transfer_contained_item":
            item = self._slot_value(slots, effect.get("item_slot"))
            destination = self._slot_value(slots, effect.get("destination_slot"))
            if item is None or destination is None:
                return False
            return self._physical_world.transfer(item, destination)

        if effect_kind == "remove_contained_item":
            item = self._slot_value(slots, effect.get("item_slot"))
            source = self._slot_value(slots, effect.get("source_slot"))
            if item is None or source is None:
                return False
            return self._physical_world.remove(item, source)

        if effect_kind == "put_contained_item":
            item = self._slot_value(slots, effect.get("item_slot"))
            destination = self._slot_value(slots, effect.get("destination_slot"))
            if item is None or destination is None:
                return False
            return self._physical_world.put(item, destination)

        if effect_kind == "set_contained_quantity":
            container = self._slot_value(slots, effect.get("container_slot"))
            item = self._slot_value(slots, effect.get("item_slot"))
            quantity = self._slot_number(slots, effect.get("quantity_slot"))
            if container is None or item is None or quantity is None:
                return False
            return self._physical_world.set_quantity(container, item, quantity)

        if effect_kind == "add_contained_quantity":
            container = self._slot_value(slots, effect.get("container_slot"))
            item = self._slot_value(slots, effect.get("item_slot"))
            quantity = self._slot_number(slots, effect.get("quantity_slot"))
            if container is None or item is None or quantity is None:
                return False
            return self._physical_world.add_quantity(container, item, quantity)

        if effect_kind == "remove_contained_quantity":
            source = self._slot_value(slots, effect.get("source_slot"))
            item = self._slot_value(slots, effect.get("item_slot"))
            quantity = self._slot_number(slots, effect.get("quantity_slot"))
            if source is None or item is None or quantity is None:
                return False
            return self._physical_world.remove_quantity(source, item, quantity)

        if effect_kind == "move_contained_quantity":
            source = self._slot_value(slots, effect.get("source_slot"))
            destination = self._slot_value(slots, effect.get("destination_slot"))
            item = self._slot_value(slots, effect.get("item_slot"))
            quantity = self._slot_number(slots, effect.get("quantity_slot"))
            if source is None or destination is None or item is None or quantity is None:
                return False
            return self._physical_world.transfer_quantity(source, destination, item, quantity)

        if effect_kind == "set_property":
            entity = self._slot_value(slots, effect.get("entity_slot"))
            property_name = effect.get("property")
            if property_name is None:
                property_name = self._slot_value(slots, effect.get("property_slot"))
            value = effect.get("value")
            if value is None:
                value = self._slot_value(slots, effect.get("value_slot"))
            if not all(isinstance(item, str) and item for item in (entity, property_name, value)):
                return False
            self._physical_world.set_property(entity, property_name, value)
            return True

        return False

    def _evaluate_state_property_question(
        self,
        effect: Mapping[str, Any],
        slots: Mapping[str, Any],
        meanings: tuple[Mapping[str, Any], ...],
    ) -> DialoguePlan:
        entity = self._slot_value(slots, effect.get("entity_slot"))
        property_name = effect.get("property")
        if property_name is None:
            property_name = self._slot_value(slots, effect.get("property_slot"))
        expected = effect.get("value")
        if expected is None:
            expected = self._slot_value(slots, effect.get("value_slot"))
        if not all(isinstance(item, str) and item for item in (entity, property_name, expected)):
            return self._unknown_plan(meanings)

        actual = self._physical_world.property_value(entity, property_name)
        if actual is None:
            truth = self._language.evaluate_meanings(meanings)
            if truth.status == "true":
                return self._confirmation_plan(meanings)
            if truth.status == "false":
                return self._negation_plan(meanings)
            return self._unknown_plan(meanings)
        if actual == expected:
            return self._confirmation_plan(meanings)
        return self._negation_plan(meanings)

    def _evaluate_location_question(
        self,
        effect: Mapping[str, Any],
        slots: Mapping[str, Any],
        meanings: tuple[Mapping[str, Any], ...],
    ) -> DialoguePlan | None:
        item = self._slot_value(slots, effect.get("item_slot"))
        container = self._slot_value(slots, effect.get("container_slot"))
        if item is None or container is None:
            return self._unknown_plan(meanings)

        if self._physical_world.container_of(item) is None:
            return None

        if self._physical_world.is_inside(item, container):
            return self._confirmation_plan(meanings)
        return self._negation_plan(meanings)

    def _answer_quantity_in_container(self, meaning: Mapping[str, Any]) -> DialoguePlan:
        item = self._slot_value({"item": meaning.get("item")}, "item")
        container = self._slot_value({"container": meaning.get("container")}, "container")
        if item is None or container is None:
            return self._unknown_plan((meaning,))

        quantity = self._physical_world.quantity_in(container, item)
        if quantity is None:
            return self._unknown_plan((meaning,))

        return DialoguePlan(
            "answer",
            (meaning,),
            response_meaning={
                "kind": "quantity_answer",
                "quantity": quantity,
                "item": item,
                "number": "singular" if quantity == 1 else "plural",
                "ending": {
                    "kind": "terminal_punctuation",
                    "mark": ".",
                    "sentence_type": "declarative",
                },
            },
        )

    def _answer_physical_location(
        self,
        meaning: Mapping[str, Any],
    ) -> DialoguePlan | None:
        subject = meaning.get("subject")
        entity = self._slot_value({"subject": subject}, "subject")
        if entity is None:
            return None

        location = self._physical_world.container_of(entity)
        if location is None:
            return None

        answer_meaning = {
            "kind": "clause",
            "subject": {
                "kind": "entity",
                "value": entity,
                "definiteness": "definite",
            },
            "verb_phrase": {
                "kind": "verb_phrase",
                "lemma": "be",
                "tense": "present",
                "complement": {
                    "kind": "prepositional_phrase",
                    "relation": "in",
                    "object": {
                        "kind": "entity",
                        "value": location,
                        "definiteness": "definite",
                    },
                },
            },
            "ending": {
                "kind": "terminal_punctuation",
                "mark": ".",
                "sentence_type": "declarative",
            },
        }
        return DialoguePlan("answer", (meaning,), response_meaning=answer_meaning)

    def _answer_contained_object(self, meaning: Mapping[str, Any]) -> DialoguePlan:
        container = self._slot_value({"container": meaning.get("container")}, "container")
        if container is None:
            return self._unknown_plan((meaning,))

        contents = self._physical_world.contents(container, recursive=True)
        subject = {
            "kind": "entity",
            "value": container,
            "definiteness": "definite",
        }
        ending = {
            "kind": "terminal_punctuation",
            "mark": ".",
            "sentence_type": "declarative",
        }

        if not contents:
            answer_meaning = {
                "kind": "clause",
                "subject": subject,
                "verb_phrase": {
                    "kind": "verb_phrase",
                    "lemma": "be",
                    "tense": "present",
                    "complement": {
                        "kind": "adjective",
                        "value": "empty",
                        "property": "contents",
                    },
                },
                "ending": ending,
            }
        else:
            clauses = [
                {
                    "kind": "clause",
                    "subject": subject,
                    "verb_phrase": {
                        "kind": "verb_phrase",
                        "lemma": "contain",
                        "tense": "present",
                        "complement": {
                            "kind": "direct_object",
                            "object": {
                                "kind": "entity",
                                "value": item,
                                "definiteness": "definite",
                            },
                        },
                    },
                }
                for item in contents
            ]
            if len(clauses) == 1:
                answer_meaning = {**clauses[0], "ending": ending}
            else:
                answer_meaning = clauses[0]
                for clause in clauses[1:]:
                    answer_meaning = {
                        "kind": "logical_compound",
                        "operator": "and",
                        "operands": [answer_meaning, clause],
                        "ending": ending,
                    }

        return DialoguePlan("answer", (meaning,), response_meaning=answer_meaning)

    @staticmethod
    def _slot_number(slots: Mapping[str, Any], slot: Any) -> int | None:
        if not isinstance(slot, str):
            return None
        value = slots.get(slot)
        if isinstance(value, Mapping):
            value = value.get("value")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    @staticmethod
    def _slot_value(slots: Mapping[str, Any], slot: Any) -> str | None:
        if not isinstance(slot, str):
            return None
        value = slots.get(slot)
        if isinstance(value, Mapping):
            value = value.get("value")
        return value if isinstance(value, str) and value else None

    def _resolve_references(self, value: Any, role: str | None = None) -> Any:
        if isinstance(value, Mapping) and value.get("kind") == "logical_compound":
            operands = value.get("operands")
            if not isinstance(operands, list) or not operands:
                return None

            resolved_operands: list[Mapping[str, Any]] = []
            for operand in operands:
                if not isinstance(operand, Mapping):
                    return None
                resolved = self._resolve_references(operand)
                if not isinstance(resolved, Mapping):
                    return None
                resolved_operands.append(resolved)
                self._remember_subject(resolved)

            return {**value, "operands": resolved_operands}

        if isinstance(value, Mapping):
            resolved = {
                key: self._resolve_references(
                    item,
                    key if key in {"subject", "object"} else role,
                )
                for key, item in value.items()
            }
            if value.get("reference") == "salient":
                referent = (
                    self._context.salient_subject
                    if role == "subject"
                    else self._context.salient_object or self._context.salient_subject
                    if role == "object"
                    else None
                )
                if referent is None:
                    return None
                resolved["value"] = referent
                resolved.pop("reference", None)
            return resolved
        if isinstance(value, list):
            return [self._resolve_references(item, role) for item in value]
        return value

    def _remember_subject(self, meaning: Mapping[str, Any]) -> None:
        if meaning.get("kind") == "logical_compound":
            operands = meaning.get("operands")
            if isinstance(operands, list):
                for operand in operands:
                    if isinstance(operand, Mapping):
                        self._remember_subject(operand)
            return

        subject = meaning.get("subject")
        subject_value = (
            subject.get("value")
            if isinstance(subject, Mapping) and subject.get("reference") != "salient"
            else None
        )

        verb_phrase = meaning.get("verb_phrase")
        complement = verb_phrase.get("complement") if isinstance(verb_phrase, Mapping) else None
        object_meaning = complement.get("object") if isinstance(complement, Mapping) else None
        object_value = (
            object_meaning.get("value")
            if isinstance(object_meaning, Mapping) and object_meaning.get("reference") != "salient"
            else None
        )

        if isinstance(subject_value, str) and subject_value:
            self._context.salient_subject = (
                object_value
                if subject_value == "you" and isinstance(object_value, str) and object_value
                else subject_value
            )

        if isinstance(object_value, str) and object_value:
            self._context.salient_object = object_value

    @staticmethod
    def _confirmation_plan(meanings: tuple[Mapping[str, Any], ...]) -> DialoguePlan:
        return DialoguePlan(
            "confirmation",
            meanings,
            response_meaning={
                "kind": "confirmation_response",
                "response": "affirmative",
                "ending": {
                    "kind": "terminal_punctuation",
                    "mark": ".",
                    "sentence_type": "declarative",
                },
            },
        )

    @staticmethod
    def _negation_plan(meanings: tuple[Mapping[str, Any], ...]) -> DialoguePlan:
        return DialoguePlan(
            "negation",
            meanings,
            response_meaning={
                "kind": "confirmation_response",
                "response": "negative",
                "ending": {
                    "kind": "terminal_punctuation",
                    "mark": ".",
                    "sentence_type": "declarative",
                },
            },
        )

    @staticmethod
    def _unrecognized_plan(
        meanings: tuple[Mapping[str, Any], ...] = (),
    ) -> DialoguePlan:
        return DialoguePlan(
            "unrecognized",
            meanings,
            response_meaning={
                "kind": "uncertainty_response",
                "speaker": "first_person",
                "polarity": "negative",
                "verb": "understand",
                "ending": {
                    "kind": "terminal_punctuation",
                    "mark": ".",
                    "sentence_type": "declarative",
                },
            },
        )

    @staticmethod
    def _ambiguous_plan(
        meanings: tuple[Mapping[str, Any], ...] = (),
        answers: tuple[str, ...] = (),
    ) -> DialoguePlan:
        return DialoguePlan(
            "ambiguous",
            meanings,
            answers,
            response_meaning={
                "kind": "ambiguity_response",
                "subject": "existential",
                "copula": "present",
                "degree": "comparative",
                "comparison": "than",
                "count": "one",
                "quality": "possible",
                "entity": "answer",
                "ending": {
                    "kind": "terminal_punctuation",
                    "mark": ".",
                    "sentence_type": "declarative",
                },
            },
        )

    @staticmethod
    def _unknown_plan(
        meanings: tuple[Mapping[str, Any], ...] = (),
    ) -> DialoguePlan:
        return DialoguePlan(
            "unknown",
            meanings,
            response_meaning={
                "kind": "uncertainty_response",
                "speaker": "first_person",
                "polarity": "negative",
                "verb": "know",
                "ending": {
                    "kind": "terminal_punctuation",
                    "mark": ".",
                    "sentence_type": "declarative",
                },
            },
        )
