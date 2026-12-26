"""First-order symbolic facts, unification, and rule-based inference."""
from __future__ import annotations
import re
from dataclasses import dataclass
from itertools import count
from typing import TypeAlias
from .stream import TokenStream

@dataclass(frozen=True, slots=True)
class Atom:
    predicate: str
    arguments: tuple[str, ...]

@dataclass(frozen=True, slots=True)
class Rule:
    head: Atom
    body: tuple[Atom, ...]

Substitution: TypeAlias = dict[str, str]
_VARIABLE = re.compile(r"\?[A-Za-z_][A-Za-z0-9_]*\Z")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")

def _split_arguments(source: str) -> tuple[str, ...]:
    parts, start, depth = [], 0, 0
    for index, character in enumerate(source):
        if character == "(": depth += 1
        elif character == ")":
            depth -= 1
            if depth < 0: raise ValueError("Unbalanced parentheses.")
        elif character == "," and depth == 0:
            parts.append(source[start:index].strip())
            start = index + 1
    if depth: raise ValueError("Unbalanced parentheses.")
    parts.append(source[start:].strip())
    return tuple(parts)

def parse_atom(source: str) -> Atom:
    source = source.strip()
    opening = source.find("(")
    if opening <= 0 or not source.endswith(")"):
        raise ValueError(f"Expected predicate(arguments): {source!r}")
    predicate = source[:opening].strip()
    if not _NAME.fullmatch(predicate): raise ValueError(f"Invalid predicate: {predicate!r}")
    arguments = _split_arguments(source[opening + 1:-1])
    if not arguments or any(not (_VARIABLE.fullmatch(x) or _NAME.fullmatch(x)) for x in arguments):
        raise ValueError(f"Invalid arguments: {source!r}")
    return Atom(predicate, arguments)

def _is_variable(term: str) -> bool:
    """Distinguish logic variables from literal terms such as punctuation."""
    return _VARIABLE.fullmatch(term) is not None

def _walk(term: str, subst: Substitution) -> str:
    while _is_variable(term) and term in subst:
        next_term = subst[term]
        if next_term == term: break
        term = next_term
    return term

def _unify(left: Atom, right: Atom, subst: Substitution) -> Substitution | None:
    if left.predicate != right.predicate or len(left.arguments) != len(right.arguments): return None
    result, pending = dict(subst), list(zip(left.arguments, right.arguments))
    while pending:
        a, b = pending.pop()
        a, b = _walk(a, result), _walk(b, result)
        if a == b: continue
        if _is_variable(a): result[a] = b
        elif _is_variable(b): result[b] = a
        else: return None
    return result

def _substitute(atom: Atom, subst: Substitution) -> Atom:
    return Atom(atom.predicate, tuple(_walk(x, subst) for x in atom.arguments))

def _variables(atom: Atom) -> set[str]:
    return {x for x in atom.arguments if _is_variable(x)}

def _variant_key(atom: Atom) -> Atom:
    names, terms = {}, []
    for term in atom.arguments:
        if _is_variable(term):
            names.setdefault(term, f"?{len(names)}")
            terms.append(names[term])
        else: terms.append(term)
    return Atom(atom.predicate, tuple(terms))

class InferenceEngine:
    """A small Datalog-style engine. Facts: parent(Mira, Leo); rules use <-; variables start with ?."""
    def __init__(self, stream: TokenStream | None = None) -> None:
        self.stream = stream if stream is not None else TokenStream()
        self._facts: set[Atom] = set()
        self._facts_by_predicate: dict[str, set[Atom]] = {}
        self._rules: list[Rule] = []
        self._revision = 0
        self._rule_ids = count()

    def add_fact(self, expression: str) -> bool:
        return self.add_fact_atom(parse_atom(expression))

    @property
    def revision(self) -> int:
        """Return the version of the fact and rule knowledge store."""
        return self._revision

    def add_fact_atom(self, fact: Atom) -> bool:
        """Store a typed ground atom without restricting its terms to identifiers."""
        self._validate_atom(fact)
        if _variables(fact):
            raise ValueError("Stored facts must contain only concrete terms.")
        if fact in self._facts:
            return False
        self._facts.add(fact)
        self._facts_by_predicate.setdefault(fact.predicate, set()).add(fact)
        self._revision += 1
        return True

    def retract_fact(self, expression: str) -> bool:
        return self.retract_fact_atom(parse_atom(expression))

    def retract_fact_atom(self, fact: Atom) -> bool:
        """Retract a typed ground atom."""
        self._validate_atom(fact)
        if _variables(fact):
            raise ValueError("Retracted facts must contain only concrete terms.")
        if fact not in self._facts:
            return False
        self._facts.remove(fact)
        predicate_facts = self._facts_by_predicate[fact.predicate]
        predicate_facts.remove(fact)
        if not predicate_facts:
            del self._facts_by_predicate[fact.predicate]
        self._revision += 1
        return True

    def add_rule(self, expression: str) -> bool:
        if "<-" not in expression: raise ValueError("A rule must use head(...) <- body(...).")
        head_text, body_text = expression.split("<-", 1)
        head = parse_atom(head_text)
        body = tuple(parse_atom(part) for part in _split_arguments(body_text))
        if not body: raise ValueError("A rule must have a body.")
        body_variables = set().union(*(_variables(atom) for atom in body))
        if not _variables(head).issubset(body_variables):
            raise ValueError("Every head variable must occur in the body.")
        rule = Rule(head, body)
        if rule in self._rules: return False
        self._rules.append(rule)
        self._revision += 1
        return True

    def query(self, expression: str) -> tuple[Substitution, ...]:
        return self.query_atom(parse_atom(expression))

    def query_atom(self, goal: Atom) -> tuple[Substitution, ...]:
        """Query a typed atom, allowing arbitrary concrete term strings."""
        self._validate_atom(goal)
        variables = tuple(x for x in goal.arguments if _is_variable(x))
        answers, seen = [], set()
        for subst in self._solve(goal, {}, 0, frozenset()):
            answer = {x: _walk(x, subst) for x in variables}
            if any(_is_variable(value) for value in answer.values()):
                continue
            key = tuple(answer[x] for x in variables)
            if key not in seen:
                seen.add(key)
                answers.append(answer)
        return tuple(answers)

    @staticmethod
    def _validate_atom(atom: Atom) -> None:
        if not isinstance(atom, Atom):
            raise TypeError("Expected an Atom.")
        if not _NAME.fullmatch(atom.predicate):
            raise ValueError(f"Invalid predicate: {atom.predicate!r}")
        if not atom.arguments or any(not isinstance(value, str) or not value for value in atom.arguments):
            raise ValueError("Atom arguments must be non-empty strings.")

    def facts(self) -> tuple[Atom, ...]:
        return tuple(sorted(self._facts, key=lambda x: (x.predicate, x.arguments)))

    def rules(self) -> tuple[Rule, ...]:
        return tuple(self._rules)

    def _solve(self, goal: Atom, subst: Substitution, depth: int, ancestors: frozenset[Atom]):
        if depth > 64: return
        resolved = _substitute(goal, subst)
        key = _variant_key(resolved)
        if key in ancestors: return
        ancestors = ancestors | {key}
        for fact in sorted(
            self._facts_by_predicate.get(resolved.predicate, ()),
            key=lambda item: item.arguments,
        ):
            result = _unify(resolved, fact, subst)
            if result is not None: yield result
        for rule in self._rules:
            fresh = self._fresh_rule(rule)
            result = _unify(resolved, fresh.head, subst)
            if result is not None:
                yield from self._solve_body(fresh.body, result, depth + 1, ancestors)

    def _solve_body(self, goals: tuple[Atom, ...], subst: Substitution, depth: int, ancestors: frozenset[Atom]):
        if not goals:
            yield subst
            return
        first = _substitute(goals[0], subst)
        for result in self._solve(first, subst, depth, ancestors):
            yield from self._solve_body(goals[1:], result, depth, ancestors)

    def _fresh_rule(self, rule: Rule) -> Rule:
        suffix = next(self._rule_ids)
        variables = set().union(_variables(rule.head), *(_variables(x) for x in rule.body))
        names = {x: f"?__rule_{suffix}_{x[1:]}" for x in variables}
        def rename(atom: Atom) -> Atom:
            return Atom(atom.predicate, tuple(names.get(x, x) for x in atom.arguments))
        return Rule(rename(rule.head), tuple(rename(x) for x in rule.body))

    def append_user_turn(self, text: str) -> None:
        self.stream.append_turn("user", text)

    def append_assistant_turn(self, text: str) -> None:
        self.stream.append_turn("assistant", text)
