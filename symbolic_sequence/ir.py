"""Canonical, backend-independent execution IR (GPU roadmap, Phase 1).

The IR stores the hot-path symbolic state as interned integer IDs and flat,
offset-based (CSR-style) buffers. It has no CUDA, Triton, or device
assumptions, and it carries no Python object identity: two IR values with the
same contents are the same state. Every constructor validates its invariants,
so an invalid state cannot be produced silently.

Layout summary:

* predicates / terms: append-only string tables. A term is a constant or a
  variable, recorded explicitly in ``term_kinds`` and checked against the name.
* atoms: unique ``(predicate, argument terms)`` rows in CSR form
  (``atom_offsets`` / ``atom_args``).
* facts: a strictly increasing set of ground atom IDs.
* rules: ``rule_head`` plus a CSR body (``rule_body_offsets`` / ``rule_body``).
* execution state: a frontier of branches (pending goal atoms, sorted variable
  bindings, a proof reference), an append-only proof DAG, and emitted tokens.

The exact frontier and proof layout is provisional. The roadmap requires that
it be measured before it is fixed, so it is kept outside the program buffers.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .inference import Atom, Rule

FORMAT_NAME = "logos-ir"
FORMAT_VERSION = 1
NO_RULE = -1
NO_PROOF = -1

CONSTANT = 0
VARIABLE = 1

_PREDICATE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_VARIABLE = re.compile(r"\?[A-Za-z_][A-Za-z0-9_]*\Z")


class IRValidationError(ValueError):
    """Raised when an IR value or serialized document violates its invariants."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise IRValidationError(message)


def _int_tuple(name: str, values: Iterable[Any]) -> tuple[int, ...]:
    result = []
    for value in values:
        # type(...) is int rejects bool, which is a subclass of int.
        if type(value) is not int:
            raise IRValidationError(f"{name} must contain only integers.")
        result.append(value)
    return tuple(result)


def _validate_offsets(name: str, offsets: tuple[int, ...], count: int, total: int) -> None:
    _require(len(offsets) == count + 1, f"{name} must have one more entry than its rows.")
    _require(offsets[0] == 0, f"{name} must start at 0.")
    _require(offsets[-1] == total, f"{name} must end at the length of its data.")
    for previous, current in zip(offsets, offsets[1:]):
        _require(previous <= current, f"{name} must be non-decreasing.")


@dataclass(frozen=True, slots=True)
class IRProgram:
    """Immutable knowledge base: symbols, atoms, facts, and rules in flat buffers."""

    predicates: tuple[str, ...]
    predicate_arity: tuple[int, ...]
    terms: tuple[str, ...]
    term_kinds: tuple[int, ...]
    atom_predicate: tuple[int, ...]
    atom_offsets: tuple[int, ...]
    atom_args: tuple[int, ...]
    facts: tuple[int, ...]
    rule_head: tuple[int, ...]
    rule_body_offsets: tuple[int, ...]
    rule_body: tuple[int, ...]

    def __post_init__(self) -> None:
        self.validate()

    # ----- validation -------------------------------------------------------

    def validate(self) -> None:
        self._validate_symbols()
        self._validate_atoms()
        self._validate_facts()
        self._validate_rules()

    def _validate_symbols(self) -> None:
        _require(len(self.predicates) == len(self.predicate_arity), "Predicate arity table length mismatch.")
        _require(len(set(self.predicates)) == len(self.predicates), "Predicate names must be unique.")
        for name, arity in zip(self.predicates, self.predicate_arity):
            _require(isinstance(name, str) and _PREDICATE.fullmatch(name) is not None,
                     f"Invalid predicate name: {name!r}.")
            _require(arity >= 1, f"Predicate {name!r} must have arity of at least 1.")

        _require(len(self.term_kinds) == len(self.terms), "Term kind table length mismatch.")
        _require(len(set(self.terms)) == len(self.terms), "Term names must be unique.")
        for name, kind in zip(self.terms, self.term_kinds):
            _require(isinstance(name, str) and name != "", "Term names must be non-empty strings.")
            _require(kind in (CONSTANT, VARIABLE), f"Invalid term kind for {name!r}.")
            is_variable = _VARIABLE.fullmatch(name) is not None
            _require(is_variable == (kind == VARIABLE),
                     f"Term kind for {name!r} disagrees with its name.")

    def _validate_atoms(self) -> None:
        atom_count = len(self.atom_predicate)
        _validate_offsets("atom_offsets", self.atom_offsets, atom_count, len(self.atom_args))
        seen: set[tuple[int, tuple[int, ...]]] = set()
        for atom_id in range(atom_count):
            predicate = self.atom_predicate[atom_id]
            _require(0 <= predicate < len(self.predicates), f"Atom {atom_id} has an unknown predicate.")
            args = self.atom_args[self.atom_offsets[atom_id]:self.atom_offsets[atom_id + 1]]
            _require(len(args) == self.predicate_arity[predicate],
                     f"Atom {atom_id} has the wrong number of arguments.")
            for term in args:
                _require(0 <= term < len(self.terms), f"Atom {atom_id} references an unknown term.")
            key = (predicate, args)
            _require(key not in seen, "Atoms must be unique (canonical interning).")
            seen.add(key)

    def _validate_facts(self) -> None:
        _require(all(0 <= atom < len(self.atom_predicate) for atom in self.facts),
                 "A fact references an unknown atom.")
        _require(all(a < b for a, b in zip(self.facts, self.facts[1:])),
                 "Facts must be a strictly increasing set of atom IDs.")
        for atom in self.facts:
            _require(not any(self.term_kinds[t] == VARIABLE for t in self.atom_terms(atom)),
                     "Stored facts must be ground.")

    def _validate_rules(self) -> None:
        rule_count = len(self.rule_head)
        _validate_offsets("rule_body_offsets", self.rule_body_offsets, rule_count, len(self.rule_body))
        atom_count = len(self.atom_predicate)
        _require(all(0 <= atom < atom_count for atom in self.rule_head), "A rule head references an unknown atom.")
        _require(all(0 <= atom < atom_count for atom in self.rule_body), "A rule body references an unknown atom.")
        seen: set[tuple[int, tuple[int, ...]]] = set()
        for rule_id in range(rule_count):
            body = self.rule_body_atoms(rule_id)
            _require(len(body) >= 1, f"Rule {rule_id} must have a body.")
            head_vars = {t for t in self.atom_terms(self.rule_head[rule_id]) if self.term_kinds[t] == VARIABLE}
            body_vars = {t for atom in body for t in self.atom_terms(atom) if self.term_kinds[t] == VARIABLE}
            _require(head_vars <= body_vars, f"Rule {rule_id} has a head variable absent from its body.")
            key = (self.rule_head[rule_id], body)
            _require(key not in seen, "Rules must be unique.")
            seen.add(key)

    # ----- accessors --------------------------------------------------------

    def atom_terms(self, atom: int) -> tuple[int, ...]:
        return self.atom_args[self.atom_offsets[atom]:self.atom_offsets[atom + 1]]

    def rule_body_atoms(self, rule: int) -> tuple[int, ...]:
        return self.rule_body[self.rule_body_offsets[rule]:self.rule_body_offsets[rule + 1]]

    def atom_to_atom(self, atom: int) -> Atom:
        return Atom(self.predicates[self.atom_predicate[atom]],
                    tuple(self.terms[t] for t in self.atom_terms(atom)))

    def decode_facts(self) -> tuple[Atom, ...]:
        """Facts as ``Atom`` values, sorted exactly as ``InferenceEngine.facts()`` sorts them."""
        decoded = [self.atom_to_atom(atom) for atom in self.facts]
        return tuple(sorted(decoded, key=lambda x: (x.predicate, x.arguments)))

    def decode_rules(self) -> tuple[Rule, ...]:
        return tuple(
            Rule(self.atom_to_atom(self.rule_head[r]),
                 tuple(self.atom_to_atom(a) for a in self.rule_body_atoms(r)))
            for r in range(len(self.rule_head))
        )

    # ----- serialization ----------------------------------------------------

    def to_dict(self) -> dict[str, list[Any]]:
        return {
            "predicates": list(self.predicates),
            "predicate_arity": list(self.predicate_arity),
            "terms": list(self.terms),
            "term_kinds": list(self.term_kinds),
            "atom_predicate": list(self.atom_predicate),
            "atom_offsets": list(self.atom_offsets),
            "atom_args": list(self.atom_args),
            "facts": list(self.facts),
            "rule_head": list(self.rule_head),
            "rule_body_offsets": list(self.rule_body_offsets),
            "rule_body": list(self.rule_body),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IRProgram:
        return cls(
            predicates=_str_tuple("predicates", data),
            predicate_arity=_int_tuple("predicate_arity", _list(data, "predicate_arity")),
            terms=_str_tuple("terms", data),
            term_kinds=_int_tuple("term_kinds", _list(data, "term_kinds")),
            atom_predicate=_int_tuple("atom_predicate", _list(data, "atom_predicate")),
            atom_offsets=_int_tuple("atom_offsets", _list(data, "atom_offsets")),
            atom_args=_int_tuple("atom_args", _list(data, "atom_args")),
            facts=_int_tuple("facts", _list(data, "facts")),
            rule_head=_int_tuple("rule_head", _list(data, "rule_head")),
            rule_body_offsets=_int_tuple("rule_body_offsets", _list(data, "rule_body_offsets")),
            rule_body=_int_tuple("rule_body", _list(data, "rule_body")),
        )


def _list(data: Mapping[str, Any], key: str) -> list[Any]:
    _require(key in data, f"Missing field: {key}.")
    value = data[key]
    _require(isinstance(value, list), f"Field {key} must be a list.")
    return value


def _str_tuple(key: str, data: Mapping[str, Any]) -> tuple[str, ...]:
    values = _list(data, key)
    _require(all(isinstance(v, str) for v in values), f"Field {key} must contain only strings.")
    return tuple(values)


class IRBuilder:
    """Interns symbols and atoms in first-seen order, producing a canonical program."""

    def __init__(self) -> None:
        self._predicates: dict[str, int] = {}
        self._predicate_names: list[str] = []
        self._predicate_arity: list[int] = []
        self._terms: dict[str, int] = {}
        self._term_names: list[str] = []
        self._atoms: dict[tuple[int, tuple[int, ...]], int] = {}
        self._atom_predicate: list[int] = []
        self._atom_rows: list[tuple[int, ...]] = []

    def predicate(self, name: str, arity: int) -> int:
        if name in self._predicates:
            known = self._predicate_arity[self._predicates[name]]
            _require(known == arity, f"Predicate {name!r} used with arities {known} and {arity}.")
            return self._predicates[name]
        self._predicates[name] = len(self._predicate_names)
        self._predicate_names.append(name)
        self._predicate_arity.append(arity)
        return self._predicates[name]

    def term(self, name: str) -> int:
        if name not in self._terms:
            _require(isinstance(name, str) and name != "", "Terms must be non-empty strings.")
            self._terms[name] = len(self._term_names)
            self._term_names.append(name)
        return self._terms[name]

    def atom(self, atom: Atom) -> int:
        predicate = self.predicate(atom.predicate, len(atom.arguments))
        args = tuple(self.term(x) for x in atom.arguments)
        key = (predicate, args)
        if key not in self._atoms:
            self._atoms[key] = len(self._atom_rows)
            self._atom_predicate.append(predicate)
            self._atom_rows.append(args)
        return self._atoms[key]

    def build(self, facts: Iterable[Atom] = (), rules: Iterable[Rule] = ()) -> IRProgram:
        fact_ids = sorted({self.atom(fact) for fact in facts})
        head_ids: list[int] = []
        body_offsets = [0]
        body_ids: list[int] = []
        seen_rules: set[tuple[int, tuple[int, ...]]] = set()
        for rule in rules:
            head = self.atom(rule.head)
            body = tuple(self.atom(atom) for atom in rule.body)
            if (head, body) in seen_rules:  # same deduplication as InferenceEngine.add_rule
                continue
            seen_rules.add((head, body))
            head_ids.append(head)
            body_ids.extend(body)
            body_offsets.append(len(body_ids))
        offsets = [0]
        flat: list[int] = []
        for row in self._atom_rows:
            flat.extend(row)
            offsets.append(len(flat))
        return IRProgram(
            predicates=tuple(self._predicate_names),
            predicate_arity=tuple(self._predicate_arity),
            terms=tuple(self._term_names),
            term_kinds=tuple(VARIABLE if _VARIABLE.fullmatch(n) else CONSTANT for n in self._term_names),
            atom_predicate=tuple(self._atom_predicate),
            atom_offsets=tuple(offsets),
            atom_args=tuple(flat),
            facts=tuple(fact_ids),
            rule_head=tuple(head_ids),
            rule_body_offsets=tuple(body_offsets),
            rule_body=tuple(body_ids),
        )


@dataclass(frozen=True, slots=True)
class ProofNode:
    """A derivation step: ``rule`` proves ``atom`` from ``premises``; ``NO_RULE`` marks a stored fact."""

    atom: int
    rule: int = NO_RULE
    premises: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Branch:
    """One derivation frontier entry: pending goal atoms, sorted variable bindings, and a proof root."""

    goals: tuple[int, ...]
    bindings: tuple[tuple[int, int], ...] = ()
    proof: int = NO_PROOF


@dataclass(frozen=True, slots=True)
class ExecutionState:
    """Mutable-state snapshot validated against the program it runs over."""

    program: IRProgram
    frontier: tuple[Branch, ...] = ()
    proofs: tuple[ProofNode, ...] = ()
    tokens: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        program = self.program
        atom_count = len(program.atom_predicate)
        term_count = len(program.terms)
        for index, node in enumerate(self.proofs):
            _require(0 <= node.atom < atom_count, f"Proof {index} references an unknown atom.")
            if node.rule == NO_RULE:
                _require(not node.premises, f"Fact proof {index} must not have premises.")
                _require(node.atom in program.facts, f"Proof {index} claims a non-stored fact.")
            else:
                _require(0 <= node.rule < len(program.rule_head), f"Proof {index} references an unknown rule.")
                body = program.rule_body_atoms(node.rule)
                _require(len(node.premises) == len(body),
                         f"Proof {index} must have one premise per body atom of its rule.")
                _require(all(0 <= p < index for p in node.premises),
                         f"Proof {index} must reference only earlier proof nodes.")
        for index, branch in enumerate(self.frontier):
            _require(all(0 <= g < atom_count for g in branch.goals),
                     f"Branch {index} has an unknown goal atom.")
            _require(branch.proof == NO_PROOF or 0 <= branch.proof < len(self.proofs),
                     f"Branch {index} references an unknown proof.")
            keys = [k for k, _ in branch.bindings]
            _require(keys == sorted(set(keys)), f"Branch {index} bindings must be unique and sorted.")
            for variable, value in branch.bindings:
                _require(0 <= variable < term_count and program.term_kinds[variable] == VARIABLE,
                         f"Branch {index} binds a non-variable term.")
                _require(0 <= value < term_count, f"Branch {index} binds to an unknown term.")
        for token in self.tokens:
            _require(0 <= token < term_count and program.term_kinds[token] == CONSTANT,
                     "Emitted tokens must be constant terms.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "program": self.program.to_dict(),
            "frontier": [
                {"goals": list(b.goals), "bindings": [list(p) for p in b.bindings], "proof": b.proof}
                for b in self.frontier
            ],
            "proofs": [{"atom": p.atom, "rule": p.rule, "premises": list(p.premises)} for p in self.proofs],
            "tokens": list(self.tokens),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionState:
        program_data = data.get("program")
        _require(isinstance(program_data, Mapping), "Field program must be an object.")
        frontier = []
        for entry in _list(data, "frontier"):
            _require(isinstance(entry, Mapping), "Each frontier entry must be an object.")
            bindings = []
            for pair in _list(entry, "bindings"):
                _require(isinstance(pair, list) and len(pair) == 2, "Each binding must be a pair.")
                bindings.append(_int_tuple("bindings", pair))
            proof = entry.get("proof", NO_PROOF)
            _require(type(proof) is int, "Branch proof must be an integer.")
            frontier.append(Branch(_int_tuple("goals", _list(entry, "goals")), tuple(bindings), proof))
        proofs = []
        for entry in _list(data, "proofs"):
            _require(isinstance(entry, Mapping), "Each proof entry must be an object.")
            atom, rule = entry.get("atom"), entry.get("rule")
            _require(type(atom) is int and type(rule) is int, "Proof atom and rule must be integers.")
            proofs.append(ProofNode(atom, rule, _int_tuple("premises", _list(entry, "premises"))))
        return cls(
            program=IRProgram.from_dict(program_data),
            frontier=tuple(frontier),
            proofs=tuple(proofs),
            tokens=_int_tuple("tokens", _list(data, "tokens")),
        )


def dumps(state: ExecutionState) -> str:
    """Canonical JSON for a state: identical states always produce identical text."""
    document = {"format": FORMAT_NAME, "version": FORMAT_VERSION, "state": state.to_dict()}
    return json.dumps(document, sort_keys=True, separators=(",", ":"))


def loads(text: str) -> ExecutionState:
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise IRValidationError(f"Invalid JSON: {error}") from error
    _require(isinstance(document, dict), "IR document must be an object.")
    _require(document.get("format") == FORMAT_NAME, "Unknown IR format.")
    _require(document.get("version") == FORMAT_VERSION, "Unsupported IR version.")
    _require(isinstance(document.get("state"), dict), "IR document must contain a state object.")
    return ExecutionState.from_dict(document["state"])
