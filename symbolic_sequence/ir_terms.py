"""Canonical encoding of nested symbolic terms for the IR (GPU roadmap, Phase 2).

``symbolic_continuation`` works on nested terms: string constants, ``Variable``
values, and ``Expression`` trees. This module stores such terms as flat
records. Each node is a string constant, a variable, or an expression with
argument node IDs. The table is append-only and interned, so identical
subterms share one node. Every argument refers to an earlier node, so the
structure is acyclic by construction, and validation rejects anything else.

This is an encoding only. It does not perform unification or rewriting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .symbolic_continuation import Expression, Variable

KIND_STRING = 0
KIND_VARIABLE = 1
KIND_EXPRESSION = 2
_KINDS = (KIND_STRING, KIND_VARIABLE, KIND_EXPRESSION)


class TermEncodingError(ValueError):
    """Raised when a term table or serialized term violates its invariants."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TermEncodingError(message)


@dataclass(frozen=True, slots=True)
class TermTable:
    """Flat, validated storage for nested terms."""

    names: tuple[str, ...]        # Interned text: constant values, variable names, expression names.
    kinds: tuple[int, ...]        # One of KIND_STRING, KIND_VARIABLE, KIND_EXPRESSION per node.
    text: tuple[int, ...]         # Index into ``names`` for each node.
    arg_offsets: tuple[int, ...]  # CSR offsets into ``args``; length = nodes + 1.
    args: tuple[int, ...]         # Argument node IDs, all smaller than the owning node's ID.

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        nodes = len(self.kinds)
        _require(len(self.text) == nodes, "Text table length mismatch.")
        _require(len(self.arg_offsets) == nodes + 1, "Argument offsets must have one more entry than nodes.")
        _require(self.arg_offsets[0] == 0, "Argument offsets must start at 0.")
        _require(self.arg_offsets[-1] == len(self.args), "Argument offsets must end at the argument count.")
        _require(all(a <= b for a, b in zip(self.arg_offsets, self.arg_offsets[1:])),
                 "Argument offsets must be non-decreasing.")
        _require(len(set(self.names)) == len(self.names), "Names must be unique.")
        for name in self.names:
            _require(isinstance(name, str), "Names must be strings.")
        for node in range(nodes):
            kind = self.kinds[node]
            _require(kind in _KINDS, f"Node {node} has an invalid kind.")
            _require(0 <= self.text[node] < len(self.names), f"Node {node} references an unknown name.")
            name = self.names[self.text[node]]
            args = self.node_args(node)
            if kind == KIND_STRING:
                _require(not args, f"Constant node {node} must not have arguments.")
            elif kind == KIND_VARIABLE:
                _require(not args, f"Variable node {node} must not have arguments.")
                _require(name != "" and not any(c.isspace() for c in name),
                         f"Variable node {node} must have a single-token name.")
            else:
                _require(name != "" and not any(c.isspace() for c in name),
                         f"Expression node {node} must have a single-token name.")
            for arg in args:
                _require(0 <= arg < node, f"Node {node} must reference only earlier nodes.")

    def node_args(self, node: int) -> tuple[int, ...]:
        return self.args[self.arg_offsets[node]:self.arg_offsets[node + 1]]

    def decode(self, node: int) -> str | Variable | Expression:
        """Rebuild the term that node ``node`` represents."""
        _require(0 <= node < len(self.kinds), "Unknown node.")
        name = self.names[self.text[node]]
        kind = self.kinds[node]
        if kind == KIND_STRING:
            return name
        if kind == KIND_VARIABLE:
            return Variable(name)
        return Expression(name, tuple(self.decode(a) for a in self.node_args(node)))

    def to_dict(self) -> dict[str, list[Any]]:
        return {
            "names": list(self.names),
            "kinds": list(self.kinds),
            "text": list(self.text),
            "arg_offsets": list(self.arg_offsets),
            "args": list(self.args),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TermTable:
        def ints(key: str) -> tuple[int, ...]:
            values = data.get(key)
            _require(isinstance(values, list), f"Field {key} must be a list.")
            _require(all(type(v) is int for v in values), f"Field {key} must contain only integers.")
            return tuple(values)

        names = data.get("names")
        _require(isinstance(names, list) and all(isinstance(n, str) for n in names),
                 "Field names must be a list of strings.")
        return cls(
            names=tuple(names),
            kinds=ints("kinds"),
            text=ints("text"),
            arg_offsets=ints("arg_offsets"),
            args=ints("args"),
        )


class TermTableBuilder:
    """Interns terms in first-seen order, sharing identical subterms."""

    def __init__(self) -> None:
        self._names: dict[str, int] = {}
        self._name_list: list[str] = []
        self._nodes: dict[tuple, int] = {}
        self._kinds: list[int] = []
        self._text: list[int] = []
        self._arg_rows: list[tuple[int, ...]] = []

    def _name(self, text: str) -> int:
        if text not in self._names:
            self._names[text] = len(self._name_list)
            self._name_list.append(text)
        return self._names[text]

    def _node(self, kind: int, text: int, args: tuple[int, ...]) -> int:
        key = (kind, text, args)
        if key not in self._nodes:
            self._nodes[key] = len(self._kinds)
            self._kinds.append(kind)
            self._text.append(text)
            self._arg_rows.append(args)
        return self._nodes[key]

    def add(self, term: str | Variable | Expression) -> int:
        if isinstance(term, str):
            return self._node(KIND_STRING, self._name(term), ())
        if isinstance(term, Variable):
            return self._node(KIND_VARIABLE, self._name(term.name), ())
        if isinstance(term, Expression):
            args = tuple(self.add(argument) for argument in term.arguments)
            return self._node(KIND_EXPRESSION, self._name(term.name), args)
        raise TypeError("Terms must be strings, Variables, or Expressions.")

    @classmethod
    def seeded(cls, table: TermTable) -> TermTableBuilder:
        """Start from an existing table, keeping every node ID unchanged."""
        builder = cls()
        builder._name_list = list(table.names)
        builder._names = {name: index for index, name in enumerate(table.names)}
        for node in range(len(table.kinds)):
            args = table.node_args(node)
            key = (table.kinds[node], table.text[node], args)
            builder._nodes.setdefault(key, node)
            builder._kinds.append(table.kinds[node])
            builder._text.append(table.text[node])
            builder._arg_rows.append(args)
        return builder

    def kind(self, node: int) -> int:
        return self._kinds[node]

    def name(self, node: int) -> str:
        return self._name_list[self._text[node]]

    def args(self, node: int) -> tuple[int, ...]:
        return self._arg_rows[node]

    def string(self, text: str) -> int:
        return self._node(KIND_STRING, self._name(text), ())

    def variable(self, name: str) -> int:
        return self._node(KIND_VARIABLE, self._name(name), ())

    def expression(self, name: str, args: Iterable[int]) -> int:
        return self._node(KIND_EXPRESSION, self._name(name), tuple(args))

    def build(self) -> TermTable:
        offsets = [0]
        flat: list[int] = []
        for row in self._arg_rows:
            flat.extend(row)
            offsets.append(len(flat))
        return TermTable(
            names=tuple(self._name_list),
            kinds=tuple(self._kinds),
            text=tuple(self._text),
            arg_offsets=tuple(offsets),
            args=tuple(flat),
        )


def encode_terms(terms: Iterable[str | Variable | Expression]) -> tuple[TermTable, tuple[int, ...]]:
    """Encode several terms into one shared table; returns the table and each term's node ID."""
    builder = TermTableBuilder()
    roots = tuple(builder.add(term) for term in terms)
    return builder.build(), roots
