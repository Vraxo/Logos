"""CPU reference executor over the canonical IR (GPU roadmap, Phase 2).

``IRExecutor`` answers atomic queries using only integer term and predicate
IDs. Its solver mirrors ``InferenceEngine``'s algorithm step for step: the
same fact order, rule order, unification order, variant-based cycle check,
depth limit, and answer deduplication. Differential tests check that both
produce identical answers in identical order.

Each answer can also carry a derivation tree (``ProofTree``). ``verify_proof``
checks a tree against the program independently of the solver: every node
must be a stored fact or a valid rule instance, with consistent variable
bindings. This is a reference implementation for correctness, not a fast
path.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import count
from typing import Iterator

from .inference import Atom
from .ir import CONSTANT, VARIABLE, IRProgram

MAX_DEPTH = 64  # Matches InferenceEngine._solve.

_VARIABLE = re.compile(r"\?[A-Za-z_][A-Za-z0-9_]*\Z")

# An encoded atom is (predicate id, tuple of term ids).
_Atom = tuple[int, tuple[int, ...]]
_Subst = dict[int, int]


class ProofVerificationError(ValueError):
    """Raised when a derivation tree is not a valid derivation of its conclusion."""


@dataclass(frozen=True, slots=True)
class ProofTree:
    """A ground derivation. ``rule`` is ``None`` for a stored fact; otherwise it indexes the program's rules."""

    atom: _Atom
    rule: int | None
    premises: tuple["ProofTree", ...] = ()


class IRExecutor:
    """Answers queries over an ``IRProgram`` with the same semantics as ``InferenceEngine``."""

    def __init__(self, program: IRProgram) -> None:
        self.program = program
        self._term_ids: dict[str, int] = {name: i for i, name in enumerate(program.terms)}
        self._extra_terms: list[str] = []  # Query terms absent from the program, indexed from len(program.terms).
        self._fresh = count()
        self._facts = self._sorted_facts()
        self._fact_keys = frozenset(self._facts)
        self._rules = tuple(
            (self._atom(program.rule_head[r]),
             tuple(self._atom(a) for a in program.rule_body_atoms(r)))
            for r in range(len(program.rule_head))
        )

    # ----- public API -------------------------------------------------------

    def query(self, goal: Atom) -> tuple[dict[str, str], ...]:
        """Return the same answers, in the same order, as ``InferenceEngine.query_atom``."""
        return tuple(answer for answer, _ in self._answers(goal))

    def query_with_proofs(self, goal: Atom) -> tuple[tuple[dict[str, str], ProofTree], ...]:
        """Answers paired with one derivation each. Answers match ``query`` exactly."""
        return tuple(self._answers(goal))

    def verify_proof(self, tree: ProofTree) -> None:
        """Check a derivation against the program. Raises ``ProofVerificationError`` if it is invalid."""
        if tree.rule is None:
            if tree.premises:
                raise ProofVerificationError("A stored-fact node must not have premises.")
            if tree.atom not in self._fact_keys:
                raise ProofVerificationError("A stored-fact node claims an atom that is not a stored fact.")
            return
        if not 0 <= tree.rule < len(self._rules):
            raise ProofVerificationError("Proof references an unknown rule.")
        head, body = self._rules[tree.rule]
        if len(tree.premises) != len(body):
            raise ProofVerificationError("A rule node needs one premise per body atom.")
        bindings: dict[int, int] = {}
        self._match(head, tree.atom, bindings)
        for pattern, premise in zip(body, tree.premises):
            self._match(pattern, premise.atom, bindings)
        for premise in tree.premises:
            self.verify_proof(premise)

    # ----- answers ----------------------------------------------------------

    def _answers(self, goal: Atom):
        predicate = self._predicate_id(goal.predicate)
        if predicate is None or len(goal.arguments) != self.program.predicate_arity[predicate]:
            return
        args = tuple(self._encode(x) for x in goal.arguments)
        variables = tuple(x for x in goal.arguments if self._is_variable_name(x))
        seen: set[tuple[str, ...]] = set()
        for subst, node in self._solve((predicate, args), {}, 0, frozenset()):
            answer = {}
            for name in variables:
                answer[name] = self._walk(self._term_ids[name], subst)
            if any(self._is_var(value) for value in answer.values()):
                continue
            named = {name: self._term_name(value) for name, value in answer.items()}
            key = tuple(named[name] for name in variables)
            if key not in seen:
                seen.add(key)
                yield named, self._ground(node, subst)

    # ----- encoding ---------------------------------------------------------

    def _predicate_id(self, name: str) -> int | None:
        try:
            return self.program.predicates.index(name)
        except ValueError:
            return None

    def _encode(self, name: str) -> int:
        if name not in self._term_ids:
            self._term_ids[name] = len(self.program.terms) + len(self._extra_terms)
            self._extra_terms.append(name)
        return self._term_ids[name]

    def _term_name(self, term: int) -> str:
        if term < len(self.program.terms):
            return self.program.terms[term]
        return self._extra_terms[term - len(self.program.terms)]

    def _is_variable_name(self, name: str) -> bool:
        return _VARIABLE.fullmatch(name) is not None

    def _is_var(self, term: int) -> bool:
        if term < 0:  # Fresh variable introduced by rule renaming.
            return True
        if term < len(self.program.terms):
            return self.program.term_kinds[term] == VARIABLE
        return self._is_variable_name(self._extra_terms[term - len(self.program.terms)])

    def _atom(self, atom: int) -> _Atom:
        return (self.program.atom_predicate[atom], self.program.atom_terms(atom))

    def _sorted_facts(self) -> tuple[_Atom, ...]:
        # Same order as InferenceEngine.facts(): by predicate name, then argument names.
        facts = [self._atom(f) for f in self.program.facts]
        return tuple(sorted(facts, key=lambda a: (self.program.predicates[a[0]],
                                                  tuple(self.program.terms[t] for t in a[1]))))

    # ----- proof helpers ----------------------------------------------------

    def _ground(self, node, subst: _Subst) -> ProofTree:
        if node[0] == "fact":
            _, resolved = node
            return ProofTree(self._ground_atom(resolved, subst), None, ())
        _, index, resolved, premises = node
        return ProofTree(self._ground_atom(resolved, subst), index,
                         tuple(self._ground(p, subst) for p in premises))

    def _ground_atom(self, atom: _Atom, subst: _Subst) -> _Atom:
        return (atom[0], tuple(self._walk(t, subst) for t in atom[1]))

    def _match(self, pattern: _Atom, ground: _Atom, bindings: dict[int, int]) -> None:
        if pattern[0] != ground[0] or len(pattern[1]) != len(ground[1]):
            raise ProofVerificationError("Predicate or arity mismatch in proof.")
        for p, g in zip(pattern[1], ground[1]):
            if self._is_var(g):
                raise ProofVerificationError("Proof conclusions must be ground.")
            if self._is_var(p):
                if bindings.setdefault(p, g) != g:
                    raise ProofVerificationError("Inconsistent variable binding in proof.")
            elif p != g:
                raise ProofVerificationError("Constant mismatch in proof.")

    # ----- solver (mirrors InferenceEngine) ---------------------------------

    def _walk(self, term: int, subst: _Subst) -> int:
        while self._is_var(term) and term in subst:
            next_term = subst[term]
            if next_term == term:
                break
            term = next_term
        return term

    def _unify(self, left: _Atom, right: _Atom, subst: _Subst) -> _Subst | None:
        if left[0] != right[0] or len(left[1]) != len(right[1]):
            return None
        result = dict(subst)
        pending = list(zip(left[1], right[1]))
        while pending:
            a, b = pending.pop()
            a, b = self._walk(a, result), self._walk(b, result)
            if a == b:
                continue
            if self._is_var(a):
                result[a] = b
            elif self._is_var(b):
                result[b] = a
            else:
                return None
        return result

    def _substitute(self, atom: _Atom, subst: _Subst) -> _Atom:
        return (atom[0], tuple(self._walk(x, subst) for x in atom[1]))

    def _variant_key(self, atom: _Atom) -> _Atom:
        names: dict[int, int] = {}
        terms = []
        for term in atom[1]:
            if self._is_var(term):
                names.setdefault(term, len(names))
                terms.append(-1 - names[term])  # Canonical variable marker, distinct from any term ID.
            else:
                terms.append(term)
        return (atom[0], tuple(terms))

    def _fresh_rule(self, rule: tuple[_Atom, tuple[_Atom, ...]]) -> tuple[_Atom, tuple[_Atom, ...]]:
        suffix = next(self._fresh)
        renamed: dict[int, int] = {}

        def rename_term(term: int) -> int:
            if not self._is_var(term):
                return term
            if term not in renamed:
                renamed[term] = -(suffix * 1_000_003 + len(renamed) + 1)
            return renamed[term]

        def rename(atom: _Atom) -> _Atom:
            return (atom[0], tuple(rename_term(t) for t in atom[1]))

        head, body = rule
        return rename(head), tuple(rename(a) for a in body)

    def _solve(self, goal: _Atom, subst: _Subst, depth: int, ancestors: frozenset) -> Iterator[tuple[_Subst, tuple]]:
        if depth > MAX_DEPTH:
            return
        resolved = self._substitute(goal, subst)
        key = self._variant_key(resolved)
        if key in ancestors:
            return
        ancestors = ancestors | {key}
        for fact in self._facts:
            result = self._unify(resolved, fact, subst)
            if result is not None:
                yield result, ("fact", resolved)
        for index, rule in enumerate(self._rules):
            head, body = self._fresh_rule(rule)
            result = self._unify(resolved, head, subst)
            if result is not None:
                for final, premises in self._solve_body(body, result, depth + 1, ancestors):
                    yield final, ("rule", index, resolved, premises)

    def _solve_body(self, goals: tuple[_Atom, ...], subst: _Subst, depth: int, ancestors: frozenset):
        if not goals:
            yield subst, ()
            return
        first = self._substitute(goals[0], subst)
        for result, node in self._solve(first, subst, depth, ancestors):
            for final, rest in self._solve_body(goals[1:], result, depth, ancestors):
                yield final, (node,) + rest
