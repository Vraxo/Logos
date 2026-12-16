"""Compatibility view over the shared first-order inference engine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .inference import Atom, InferenceEngine
from .tokens import Token


class UnsupportedInputError(ValueError):
    """Raised when an input turn is outside the experiment's symbolic syntax."""


@dataclass(frozen=True, slots=True)
class Fact:
    subject: str
    relation: str
    value: str


@dataclass(frozen=True, slots=True)
class Query:
    subject: str
    relation: str


class SymbolicState:
    """Compatibility adapter for the legacy subject/relation/value notation.

    Facts are stored as ordinary first-order Atoms in InferenceEngine. This
    class has no private fact table and can share an existing inference store.
    """

    def __init__(self, knowledge: InferenceEngine | None = None) -> None:
        self.knowledge = knowledge if knowledge is not None else InferenceEngine()

    def observe(self, tokens: Sequence[Token]) -> Query | None:
        values = tuple(token.value for token in tokens)
        if not values:
            raise UnsupportedInputError("An input turn cannot be empty.")

        operator = values[0]
        if operator == "+":
            if len(values) < 4:
                raise UnsupportedInputError(
                    "A fact must look like: + subject relation value..."
                )
            subject, relation = values[1], values[2]
            self._validate_atom(subject, "subject")
            self._validate_atom(relation, "relation")
            for value_token in values[3:]:
                self._validate_atom(value_token, "value")
            self._replace_value(subject, relation, " ".join(values[3:]))
            return None

        if operator == "-":
            if len(values) != 3:
                raise UnsupportedInputError(
                    "A retraction must look like: - subject relation"
                )
            subject, relation = values[1], values[2]
            self._validate_atom(subject, "subject")
            self._validate_atom(relation, "relation")
            self._remove_values(subject, relation)
            return None

        if operator == "?":
            if len(values) != 3:
                raise UnsupportedInputError(
                    "A query must look like: ? subject relation"
                )
            subject, relation = values[1], values[2]
            self._validate_atom(subject, "subject")
            self._validate_atom(relation, "relation")
            return Query(subject, relation)

        raise UnsupportedInputError(
            "Use '+', '-', or '?' followed by symbolic terms."
        )

    def resolve(self, query: Query) -> str | None:
        answers = self.knowledge.query_atom(
            Atom(query.relation, (query.subject, "?value"))
        )
        if len(answers) != 1:
            return None
        return answers[0]["?value"]

    def facts(self) -> tuple[Fact, ...]:
        return tuple(
            Fact(atom.arguments[0], atom.predicate, atom.arguments[1])
            for atom in self.knowledge.facts()
            if len(atom.arguments) == 2
        )

    def _replace_value(self, subject: str, relation: str, value: str) -> None:
        self._remove_values(subject, relation)
        self.knowledge.add_fact_atom(Atom(relation, (subject, value)))

    def _remove_values(self, subject: str, relation: str) -> None:
        answers = self.knowledge.query_atom(
            Atom(relation, (subject, "?value"))
        )
        for answer in answers:
            self.knowledge.retract_fact_atom(
                Atom(relation, (subject, answer["?value"]))
            )

    @staticmethod
    def _validate_atom(value: str, name: str) -> None:
        if (
            not value
            or value.startswith("<")
            or value.startswith("?")
            or any(character.isspace() for character in value)
        ):
            raise UnsupportedInputError(f"Invalid {name}: {value!r}")
