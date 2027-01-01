"""Proof-directed continuation over the IR (GPU roadmap, Phase 2).

``IRSymbolicContinuation`` runs the same algorithm as ``SymbolicContinuation``,
but on IR term nodes instead of Python terms. Rules are encoded with
``encode_rules``. Goals, pending symbols, substitutions, and rule instances are
node IDs in one shared arena. Premises are answered by ``IRExecutor``.

The control flow mirrors the Python kernel line for line. This includes the
order of rules, premises, and answers, the shared expansion budget, the depth
limit, the ancestor check, and decision grouping. Differential tests require
identical decisions, tokens, alternatives, derivation counts, and proof text.

Rules from ``rule_provider`` are called once per expanded expression, exactly
like the Python kernel. Each returned rule is encoded with ``encode_rules`` and
translated into the shared arena. Premises are answered from an IR program built
from the knowledge base. The program is rebuilt only when the engine's revision
changes, and the revision is checked at every premise query. Any change to facts
or rules advances the revision, so the program always answers as the live engine
does. A predicate used with several arities is keyed by (name, arity), which the
engine's matching already requires.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Iterable

from .inference import Atom, InferenceEngine, Rule
from .ir import IRBuilder
from .ir_executor import IRExecutor
from .ir_rules import REPLACEMENT_EXPRESSION, REPLACEMENT_LITERAL, REPLACEMENT_VARIABLE, RuleTable, encode_rules
from .ir_terms import KIND_EXPRESSION, KIND_STRING, KIND_VARIABLE, TermTableBuilder
from .stream import TokenStream
from .symbolic_continuation import ContinuationDecision, Expression, SequenceRewriteRule, Variable
from .tokens import Token


def knowledge_to_ir(knowledge: InferenceEngine):
    """Build an IR program for knowledge that may use one predicate with several arities.

    The IR allows one arity per predicate name. The engine matches a query only
    against facts and rule heads with the same name and arity, so each
    (name, arity) pair can be given its own generated predicate name without
    changing any answer. The generated names avoid every name already in use.
    Returns the program and the mapping from (name, arity) to IR predicate name.
    """
    facts, rules = knowledge.facts(), knowledge.rules()
    taken = {atom.predicate for atom in facts} | {
        atom.predicate for rule in rules for atom in (rule.head, *rule.body)
    }
    identifiers: dict[tuple[str, int], str] = {}
    counter = 0

    def identifier(atom: Atom) -> Atom:
        nonlocal counter
        key = (atom.predicate, len(atom.arguments))
        if key not in identifiers:
            while f"pred{counter}" in taken:
                counter += 1
            identifiers[key] = f"pred{counter}"
            counter += 1
        return Atom(identifiers[key], atom.arguments)

    keyed_facts = tuple(identifier(atom) for atom in facts)
    keyed_rules = tuple(Rule(identifier(rule.head), tuple(identifier(atom) for atom in rule.body)) for rule in rules)
    return IRBuilder().build(keyed_facts, keyed_rules), identifiers


@dataclass(frozen=True, slots=True)
class _Rule:
    name: str
    pattern: int
    replacement: tuple[tuple[int, int], ...]  # (replacement kind, node) pairs.
    premises: tuple[int, ...]                  # Expression nodes that encode premise atoms.


@dataclass(frozen=True, slots=True)
class _Branch:
    pending: tuple[tuple[int, int], ...]       # (LITERAL or EXPRESSION kind, node) pairs.
    proof: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Path:
    token: Token | None
    branch: _Branch


def _rule_record(table: RuleTable, index: int) -> _Rule:
    start, end = table.replacement_offsets[index], table.replacement_offsets[index + 1]
    replacement = tuple((table.replacement_kinds[i], table.replacement_nodes[i]) for i in range(start, end))
    premises = table.premise_nodes[table.premise_offsets[index]:table.premise_offsets[index + 1]]
    return _Rule(table.names[index], table.patterns[index], replacement, tuple(premises))


class IRSymbolicContinuation:
    """Expand a symbolic goal one terminal token at a time, using IR term nodes."""

    def __init__(
        self,
        goal: Expression,
        rules: Iterable[SequenceRewriteRule],
        *,
        maximum_expansions: int = 4096,
        maximum_depth: int = 64,
        knowledge: InferenceEngine | None = None,
        stream: TokenStream | None = None,
        rule_provider: Callable[[Expression], Iterable[SequenceRewriteRule]] | None = None,
    ) -> None:
        if not isinstance(goal, Expression):
            raise TypeError("A continuation goal must be an Expression.")
        if isinstance(maximum_expansions, bool) or not isinstance(maximum_expansions, int) or maximum_expansions < 1:
            raise ValueError("Maximum expansions must be a positive integer.")
        if isinstance(maximum_depth, bool) or not isinstance(maximum_depth, int) or maximum_depth < 1:
            raise ValueError("Maximum depth must be a positive integer.")
        if knowledge is not None and not isinstance(knowledge, InferenceEngine):
            raise TypeError("Knowledge must be an InferenceEngine instance.")
        if stream is not None and not isinstance(stream, TokenStream):
            raise TypeError("Stream must be a TokenStream instance.")

        if rule_provider is not None and not callable(rule_provider):
            raise TypeError("Rule provider must be callable.")

        table: RuleTable = encode_rules(tuple(rules))
        self._arena = TermTableBuilder.seeded(table.terms)  # Static rule nodes keep their IDs.
        self._rules = tuple(_rule_record(table, index) for index in range(len(table.names)))
        self._maximum_expansions = maximum_expansions
        self._maximum_depth = maximum_depth
        self._knowledge = knowledge
        self._rule_provider = rule_provider
        self._premise_executor: IRExecutor | None = None  # Built lazily; reused while the knowledge revision is unchanged.
        self._premise_source: InferenceEngine | None = None  # Engine the executor was built from.
        self._premise_revision = -1  # Knowledge revision the executor was built at.
        self._premise_identifiers: dict[tuple[str, int], str] = {}
        # Measurement counters, read through ``diagnostics``. They never affect results.
        self._executor_builds = 0
        self._provider_calls = 0
        self._provided_rules_encoded = 0
        self._conversion_seconds = 0.0
        self.stream = stream if stream is not None else TokenStream()
        goal_node = self._arena.add(goal)
        self._branches: tuple[_Branch, ...] = (_Branch(((REPLACEMENT_EXPRESSION, goal_node),), ()),)
        self._generated: tuple[Token, ...] = ()
        self._completed = False

    # ----- public API (mirrors SymbolicContinuation) -------------------------

    @property
    def generated(self) -> tuple[Token, ...]:
        return self._generated

    @property
    def is_complete(self) -> bool:
        return self._completed

    @property
    def diagnostics(self) -> dict[str, int]:
        """Counts of IR work done so far: executor builds, provider calls, and encoded provider rules."""
        return {
            "premise_executor_builds": self._executor_builds,
            "provider_calls": self._provider_calls,
            "provided_rules_encoded": self._provided_rules_encoded,
            "conversion_seconds": self._conversion_seconds,
        }

    def inspect_next(self) -> ContinuationDecision:
        if self._completed:
            return ContinuationDecision("complete")

        budget = [0]
        paths: list[_Path] = []
        truncated = False
        for branch in self._branches:
            branch_paths, branch_truncated = self._derive_first(branch, frozenset(), 0, budget)
            paths.extend(branch_paths)
            truncated = truncated or branch_truncated

        if truncated:
            return ContinuationDecision("limit", derivations=len(paths))
        if not paths:
            return ContinuationDecision("blocked")

        grouped: dict[str | None, list[_Branch]] = {}
        for path in paths:
            key = path.token.value if path.token is not None else None
            grouped.setdefault(key, []).append(path.branch)

        if len(grouped) > 1:
            alternatives = tuple("<complete>" if value is None else value for value in grouped)
            return ContinuationDecision(
                "ambiguous",
                alternatives=alternatives,
                derivations=len(paths),
                proofs=tuple(path.branch.proof for path in paths),
            )

        value, branches = next(iter(grouped.items()))
        proofs = tuple(branch.proof for branch in branches)
        if value is None:
            return ContinuationDecision("complete", derivations=len(paths), proofs=proofs)
        return ContinuationDecision("ready", token=Token(value), derivations=len(paths), proofs=proofs)

    def predict_next_token(self) -> ContinuationDecision:
        return self.inspect_next()

    def advance(self) -> ContinuationDecision:
        decision = self.predict_next_token()

        if decision.status == "ready":
            selected = decision.token
            if selected is None:
                raise RuntimeError("A ready continuation must contain a token.")

            next_branches: list[_Branch] = []
            budget = [0]
            paths: list[_Path] = []
            for branch in self._branches:
                branch_paths, truncated = self._derive_first(branch, frozenset(), 0, budget)
                if truncated:
                    return ContinuationDecision("limit")
                paths.extend(branch_paths)

            for path in paths:
                if path.token == selected:
                    next_branches.append(path.branch)
            if not next_branches:
                raise RuntimeError("The selected symbol has no supporting derivation.")

            self._branches = tuple(next_branches)
            self._generated = (*self._generated, selected)
            self.stream.append(selected)

        elif decision.status == "complete":
            self._completed = True
            self._branches = ()

        return decision

    # ----- kernel -----------------------------------------------------------

    def _derive_first(self, branch: _Branch, ancestors: frozenset, depth: int, budget: list[int]):
        if not branch.pending:
            return [_Path(None, branch)], False
        if depth >= self._maximum_depth:
            return [], True

        (kind, node), remainder = branch.pending[0], branch.pending[1:]
        if kind == REPLACEMENT_LITERAL:
            return [_Path(Token(self._arena.name(node)), _Branch(remainder, branch.proof))], False
        if kind == REPLACEMENT_VARIABLE:
            return [], False
        if node in ancestors:
            return [], False

        paths: list[_Path] = []
        truncated = False
        next_ancestors = ancestors | {node}
        available = self._rules
        if self._rule_provider is not None:
            self._provider_calls += 1
            provided = tuple(self._rule_provider(self._to_term(node)))
            if any(not isinstance(rule, SequenceRewriteRule) for rule in provided):
                raise TypeError("A rule provider must return SequenceRewriteRule instances.")
            self._provided_rules_encoded += len(provided)
            available = (*available, *(self._encode_provided(rule) for rule in provided))
        for rule in available:
            substitution = self._unify(rule.pattern, node, {})
            if substitution is None:
                continue
            for resolved in self._solve_premises(rule.premises, substitution):
                budget[0] += 1
                if budget[0] > self._maximum_expansions:
                    return paths, True
                replacement = tuple(self._substitute_symbol(k, n, resolved) for k, n in rule.replacement)
                expanded = _Branch(
                    (*replacement, *remainder),
                    (*branch.proof, self._proof_step(rule, resolved)),
                )
                child_paths, child_truncated = self._derive_first(expanded, next_ancestors, depth + 1, budget)
                paths.extend(child_paths)
                truncated = truncated or child_truncated
        return paths, truncated

    def _solve_premises(self, premises: tuple[int, ...], initial: dict[str, int]) -> tuple[dict[str, int], ...]:
        if not premises:
            return (dict(initial),)
        if self._knowledge is None:
            return ()
        if not self._premise_snapshot_is_current():
            self._executor_builds += 1
            started = perf_counter()
            revision = self._knowledge.revision
            program, self._premise_identifiers = knowledge_to_ir(self._knowledge)
            self._premise_executor = IRExecutor(program)
            self._premise_source = self._knowledge
            self._premise_revision = revision
            self._conversion_seconds += perf_counter() - started

        solutions: list[dict[str, int]] = [dict(initial)]
        for premise in premises:
            next_solutions: list[dict[str, int]] = []
            for substitution in solutions:
                instance = self._instantiate(premise, substitution)
                if instance is None:
                    continue
                predicate, arguments = instance
                for answer in self._query_premise(predicate, arguments):
                    merged = dict(substitution)
                    valid = True
                    for variable, value in answer.items():
                        name = variable.removeprefix("?")
                        resolved = self._unify(self._arena.variable(name), self._arena.string(value), merged)
                        if resolved is None:
                            valid = False
                            break
                        merged = resolved
                    if valid:
                        next_solutions.append(merged)
            solutions = next_solutions
            if not solutions:
                break
        return tuple(solutions)

    def _premise_snapshot_is_current(self) -> bool:
        """True when the cached IR program was built from this engine at its current revision.

        Every change to facts or rules advances the revision, so an unchanged revision means the
        cached program answers exactly as a fresh conversion would.
        """
        return (
            self._premise_executor is not None
            and self._premise_source is self._knowledge
            and self._premise_revision == self._knowledge.revision
        )

    def _query_premise(self, predicate: str, arguments: tuple[str, ...]):
        identifier = self._premise_identifiers.get((predicate, len(arguments)))
        if identifier is None:
            return ()  # No fact or rule head has this name and arity, so the engine finds nothing either.
        return self._premise_executor.query(Atom(identifier, arguments))

    # ----- term operations on nodes ----------------------------------------

    def _encode_provided(self, rule: SequenceRewriteRule) -> _Rule:
        """Encode one provider rule through the canonical rule encoder, then add it to the arena."""
        table = encode_rules((rule,))
        arena = self._arena
        pattern = arena.add(table.terms.decode(table.patterns[0]))
        replacement = tuple(
            (kind, arena.add(table.terms.decode(node)))
            for kind, node in zip(table.replacement_kinds, table.replacement_nodes)
        )
        premises = tuple(arena.add(table.terms.decode(node)) for node in table.premise_nodes)
        return _Rule(rule.name, pattern, replacement, premises)

    def _walk(self, node: int, subst: dict[str, int]) -> int:
        arena = self._arena
        seen: set[str] = set()
        while arena.kind(node) == KIND_VARIABLE and arena.name(node) in subst:
            name = arena.name(node)
            if name in seen:
                return node
            seen.add(name)
            node = subst[name]
        if arena.kind(node) == KIND_EXPRESSION:
            return arena.expression(arena.name(node), tuple(self._walk(a, subst) for a in arena.args(node)))
        return node

    def _contains(self, node: int, name: str) -> bool:
        arena = self._arena
        if arena.kind(node) == KIND_VARIABLE:
            return arena.name(node) == name
        if arena.kind(node) == KIND_EXPRESSION:
            return any(self._contains(a, name) for a in arena.args(node))
        return False

    def _unify(self, pattern: int, value: int, subst: dict[str, int]) -> dict[str, int] | None:
        arena = self._arena
        pattern = self._walk(pattern, subst)
        value = self._walk(value, subst)

        if arena.kind(pattern) == KIND_VARIABLE:
            if pattern == value:
                return dict(subst)
            if self._contains(value, arena.name(pattern)):
                return None
            updated = dict(subst)
            updated[arena.name(pattern)] = value
            return updated

        if arena.kind(pattern) == KIND_EXPRESSION:
            if arena.kind(value) != KIND_EXPRESSION:
                return None
            if arena.name(pattern) != arena.name(value) or len(arena.args(pattern)) != len(arena.args(value)):
                return None
            current = dict(subst)
            for p, v in zip(arena.args(pattern), arena.args(value)):
                current = self._unify(p, v, current)
                if current is None:
                    return None
            return current

        if arena.kind(value) == KIND_VARIABLE:
            return None
        return dict(subst) if pattern == value else None

    def _instantiate(self, premise: int, subst: dict[str, int]) -> tuple[str, tuple[str, ...]] | None:
        arena = self._arena
        arguments: list[str] = []
        for argument in arena.args(premise):
            if arena.kind(argument) == KIND_VARIABLE:
                value = self._walk(argument, subst)
                if arena.kind(value) == KIND_VARIABLE:
                    arguments.append(f"?{arena.name(value)}")
                elif arena.kind(value) == KIND_STRING:
                    arguments.append(arena.name(value))
                else:
                    return None
            elif arena.kind(argument) == KIND_STRING:
                arguments.append(arena.name(argument))
            else:
                return None
        return arena.name(premise), tuple(arguments)

    def _substitute_symbol(self, kind: int, node: int, subst: dict[str, int]) -> tuple[int, int]:
        arena = self._arena
        if kind == REPLACEMENT_LITERAL:
            return kind, node
        value = self._walk(node, subst)
        if arena.kind(value) == KIND_VARIABLE:
            raise ValueError(f"Unbound variable in replacement: {arena.name(value)}")
        if kind == REPLACEMENT_VARIABLE:
            if arena.kind(value) != KIND_STRING:
                raise TypeError("A terminal variable must resolve to a string.")
            return REPLACEMENT_LITERAL, value
        if arena.kind(value) != KIND_EXPRESSION:
            raise TypeError("An expression replacement must remain an Expression.")
        return REPLACEMENT_EXPRESSION, value

    def _to_term(self, node: int):
        arena = self._arena
        kind = arena.kind(node)
        if kind == KIND_STRING:
            return arena.name(node)
        if kind == KIND_VARIABLE:
            return Variable(arena.name(node))
        return Expression(arena.name(node), tuple(self._to_term(a) for a in arena.args(node)))

    def _proof_step(self, rule: _Rule, subst: dict[str, int]) -> str:
        bindings = ", ".join(
            f"{name}={self._to_term(self._walk(value, subst))!r}"
            for name, value in sorted(subst.items())
        )
        premises = []
        for premise in rule.premises:
            instance = self._instantiate(premise, subst)
            if instance is not None:
                predicate, arguments = instance
                premises.append(f"{predicate}({', '.join(arguments)})")
        premise_text = ", ".join(premises)
        detail = f" [{bindings}]" if bindings else ""
        support = f" if {premise_text}" if premise_text else ""
        return f"{rule.name}{detail}{support}"
