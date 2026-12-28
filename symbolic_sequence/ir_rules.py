"""Canonical encoding of rewrite rules for the IR (GPU roadmap, Phase 2).

A ``SequenceRewriteRule`` is encoded as flat records over one shared
``TermTable``. The pattern and the replacement symbols are term nodes. Each
premise atom is stored as an expression node whose arguments are constants or
variables, with ``?x`` mapped to ``Variable("x")``. Decoding rebuilds the rule
through its normal constructor, so every rule invariant is checked again.

Encoding only: rule matching and rewriting stay in ``symbolic_continuation``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .inference import Atom
from .ir_terms import KIND_EXPRESSION, KIND_STRING, KIND_VARIABLE, TermEncodingError, TermTable, TermTableBuilder
from .symbolic_continuation import Expression, SequenceRewriteRule, Terminal, Variable

REPLACEMENT_LITERAL = 0   # Terminal with a string value.
REPLACEMENT_VARIABLE = 1  # Terminal whose value is a bound variable.
REPLACEMENT_EXPRESSION = 2
_REPLACEMENT_KINDS = (REPLACEMENT_LITERAL, REPLACEMENT_VARIABLE, REPLACEMENT_EXPRESSION)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TermEncodingError(message)


def _atom_to_expression(atom: Atom) -> Expression:
    arguments = tuple(Variable(a[1:]) if a.startswith("?") else a for a in atom.arguments)
    return Expression(atom.predicate, arguments)


def _expression_to_atom(expression: Expression) -> Atom:
    arguments = []
    for argument in expression.arguments:
        if isinstance(argument, Variable):
            arguments.append(f"?{argument.name}")
        elif isinstance(argument, str):
            arguments.append(argument)
        else:
            raise TermEncodingError("Premise arguments must be constants or variables.")
    return Atom(expression.name, tuple(arguments))


@dataclass(frozen=True, slots=True)
class RuleTable:
    """Flat, validated storage for rewrite rules."""

    terms: TermTable
    names: tuple[str, ...]
    patterns: tuple[int, ...]              # One expression node per rule.
    replacement_offsets: tuple[int, ...]   # CSR offsets per rule; length = rules + 1.
    replacement_kinds: tuple[int, ...]
    replacement_nodes: tuple[int, ...]
    premise_offsets: tuple[int, ...]       # CSR offsets per rule; length = rules + 1.
    premise_nodes: tuple[int, ...]         # Expression nodes that encode premise atoms.

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        rules = len(self.names)
        nodes = len(self.terms.kinds)
        _require(len(self.patterns) == rules, "One pattern is required per rule.")
        _require(len(self.replacement_offsets) == rules + 1, "Replacement offsets must cover every rule.")
        _require(len(self.premise_offsets) == rules + 1, "Premise offsets must cover every rule.")
        _require(len(self.replacement_kinds) == len(self.replacement_nodes), "Replacement arrays differ in length.")
        _require(self.replacement_offsets[0] == 0 and self.replacement_offsets[-1] == len(self.replacement_nodes),
                 "Replacement offsets must span the replacement data.")
        _require(self.premise_offsets[0] == 0 and self.premise_offsets[-1] == len(self.premise_nodes),
                 "Premise offsets must span the premise data.")
        _require(all(a <= b for a, b in zip(self.replacement_offsets, self.replacement_offsets[1:])),
                 "Replacement offsets must be non-decreasing.")
        _require(all(a <= b for a, b in zip(self.premise_offsets, self.premise_offsets[1:])),
                 "Premise offsets must be non-decreasing.")
        for name in self.names:
            _require(isinstance(name, str) and name.strip() != "", "A rewrite rule must have a name.")
        for rule in range(rules):
            pattern = self.patterns[rule]
            _require(0 <= pattern < nodes and self.terms.kinds[pattern] == KIND_EXPRESSION,
                     f"Rule {rule} pattern must be an expression node.")
        for index, kind in enumerate(self.replacement_kinds):
            _require(kind in _REPLACEMENT_KINDS, f"Replacement {index} has an invalid kind.")
            node = self.replacement_nodes[index]
            _require(0 <= node < nodes, f"Replacement {index} references an unknown node.")
            node_kind = self.terms.kinds[node]
            if kind == REPLACEMENT_LITERAL:
                _require(node_kind == KIND_STRING, f"Replacement {index} must be a string node.")
            elif kind == REPLACEMENT_VARIABLE:
                _require(node_kind == KIND_VARIABLE, f"Replacement {index} must be a variable node.")
            else:
                _require(node_kind == KIND_EXPRESSION, f"Replacement {index} must be an expression node.")
        for node in self.premise_nodes:
            _require(0 <= node < nodes and self.terms.kinds[node] == KIND_EXPRESSION,
                     "Premise nodes must be expression nodes.")

    def decode_rule(self, rule: int) -> SequenceRewriteRule:
        _require(0 <= rule < len(self.names), "Unknown rule.")
        pattern = self.terms.decode(self.patterns[rule])
        replacement = []
        for index in range(self.replacement_offsets[rule], self.replacement_offsets[rule + 1]):
            kind = self.replacement_kinds[index]
            node = self.replacement_nodes[index]
            if kind == REPLACEMENT_EXPRESSION:
                replacement.append(self.terms.decode(node))
            else:
                replacement.append(Terminal(self.terms.decode(node)))
        premises = tuple(
            _expression_to_atom(self.terms.decode(node))
            for node in self.premise_nodes[self.premise_offsets[rule]:self.premise_offsets[rule + 1]]
        )
        return SequenceRewriteRule(self.names[rule], pattern, tuple(replacement), premises)

    def decode_rules(self) -> tuple[SequenceRewriteRule, ...]:
        return tuple(self.decode_rule(rule) for rule in range(len(self.names)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "terms": self.terms.to_dict(),
            "names": list(self.names),
            "patterns": list(self.patterns),
            "replacement_offsets": list(self.replacement_offsets),
            "replacement_kinds": list(self.replacement_kinds),
            "replacement_nodes": list(self.replacement_nodes),
            "premise_offsets": list(self.premise_offsets),
            "premise_nodes": list(self.premise_nodes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuleTable:
        def ints(key: str) -> tuple[int, ...]:
            values = data.get(key)
            _require(isinstance(values, list) and all(type(v) is int for v in values),
                     f"Field {key} must be a list of integers.")
            return tuple(values)

        terms = data.get("terms")
        _require(isinstance(terms, Mapping), "Field terms must be an object.")
        names = data.get("names")
        _require(isinstance(names, list) and all(isinstance(n, str) for n in names),
                 "Field names must be a list of strings.")
        return cls(
            terms=TermTable.from_dict(terms),
            names=tuple(names),
            patterns=ints("patterns"),
            replacement_offsets=ints("replacement_offsets"),
            replacement_kinds=ints("replacement_kinds"),
            replacement_nodes=ints("replacement_nodes"),
            premise_offsets=ints("premise_offsets"),
            premise_nodes=ints("premise_nodes"),
        )


def encode_rules(rules: Iterable[SequenceRewriteRule]) -> RuleTable:
    """Encode rewrite rules into one shared term table."""
    builder = TermTableBuilder()
    names, patterns = [], []
    replacement_offsets, replacement_kinds, replacement_nodes = [0], [], []
    premise_offsets, premise_nodes = [0], []
    for rule in rules:
        if not isinstance(rule, SequenceRewriteRule):
            raise TypeError("Only SequenceRewriteRule instances can be encoded.")
        names.append(rule.name)
        patterns.append(builder.add(rule.pattern))
        for symbol in rule.replacement:
            if isinstance(symbol, Expression):
                replacement_kinds.append(REPLACEMENT_EXPRESSION)
                replacement_nodes.append(builder.add(symbol))
            elif isinstance(symbol.value, Variable):
                replacement_kinds.append(REPLACEMENT_VARIABLE)
                replacement_nodes.append(builder.add(symbol.value))
            else:
                replacement_kinds.append(REPLACEMENT_LITERAL)
                replacement_nodes.append(builder.add(symbol.value))
        replacement_offsets.append(len(replacement_nodes))
        for premise in rule.premises:
            premise_nodes.append(builder.add(_atom_to_expression(premise)))
        premise_offsets.append(len(premise_nodes))
    return RuleTable(
        terms=builder.build(),
        names=tuple(names),
        patterns=tuple(patterns),
        replacement_offsets=tuple(replacement_offsets),
        replacement_kinds=tuple(replacement_kinds),
        replacement_nodes=tuple(replacement_nodes),
        premise_offsets=tuple(premise_offsets),
        premise_nodes=tuple(premise_nodes),
    )
