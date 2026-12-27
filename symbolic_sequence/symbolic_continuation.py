"""Proof-directed continuation of symbolic sequence expressions.

There are no token counts, learned probabilities, or preferred outputs. A
symbol can be emitted only when every successful derivation agrees on it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TypeAlias

from .inference import Atom, InferenceEngine
from .ir import IRBuilder
from .ir_executor import IRExecutor
from .stream import TokenStream
from .tokens import Token


@dataclass(frozen=True, slots=True)
class Variable:
    """A variable in a symbolic expression or rewrite rule."""

    name: str

    def __post_init__(self) -> None:
        if not self.name or any(character.isspace() for character in self.name):
            raise ValueError("Variable names must be non-empty single tokens.")


@dataclass(frozen=True, slots=True)
class Expression:
    """A structured symbolic expression."""

    name: str
    arguments: tuple[Term, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or any(character.isspace() for character in self.name):
            raise ValueError("Expression names must be non-empty single tokens.")
        if not isinstance(self.arguments, tuple):
            raise TypeError("Expression arguments must be a tuple.")
        if any(not isinstance(argument, (str, Variable, Expression)) for argument in self.arguments):
            raise TypeError("Expression arguments must be strings, variables, or expressions.")


@dataclass(frozen=True, slots=True)
class Terminal:
    """A literal output symbol, optionally supplied by a bound variable."""

    value: str | Variable

    def __post_init__(self) -> None:
        if not isinstance(self.value, (str, Variable)):
            raise TypeError("Terminal values must be strings or bound variables.")
        if isinstance(self.value, str):
            if not self.value:
                raise ValueError("Terminal values cannot be empty.")
            if any(character.isspace() for character in self.value):
                raise ValueError("A terminal must represent exactly one sequence symbol.")


Term: TypeAlias = str | Variable | Expression
SequenceSymbol: TypeAlias = Terminal | Expression
Substitution: TypeAlias = dict[str, Term]


@dataclass(frozen=True, slots=True)
class SequenceRewriteRule:
    """A general symbolic expansion rule, not a task-specific handler."""

    name: str
    pattern: Expression
    replacement: tuple[SequenceSymbol, ...]
    premises: tuple[Atom, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("A rewrite rule must have a name.")
        if not isinstance(self.pattern, Expression):
            raise TypeError("A rewrite pattern must be an Expression.")
        if not isinstance(self.replacement, tuple) or not isinstance(self.premises, tuple):
            raise TypeError("Rule replacements and premises must be tuples.")
        if any(not isinstance(symbol, (Terminal, Expression)) for symbol in self.replacement):
            raise TypeError("A replacement must contain Terminal or Expression symbols.")

        if any(not isinstance(premise, Atom) for premise in self.premises):
            raise TypeError("Rule premises must be Atom instances.")

        available = _variables(self.pattern)
        available.update(
            argument[1:]
            for premise in self.premises
            for argument in premise.arguments
            if argument.startswith("?")
        )
        required = set()
        for symbol in self.replacement:
            if isinstance(symbol, Terminal) and isinstance(symbol.value, Variable):
                required.add(symbol.value.name)
            elif isinstance(symbol, Expression):
                required.update(_variables(symbol))

        missing = required - available
        if missing:
            raise ValueError(
                "Every replacement variable must be bound by the rule pattern: "
                + ", ".join(sorted(missing))
            )


@dataclass(frozen=True, slots=True)
class ContinuationDecision:
    """The result of inspecting or advancing one symbolic continuation."""

    status: str
    token: Token | None = None
    alternatives: tuple[str, ...] = ()
    derivations: int = 0
    proofs: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class _Branch:
    pending: tuple[SequenceSymbol, ...]
    proof: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Path:
    token: Token | None
    branch: _Branch


class SymbolicContinuation:
    """Expand a symbolic goal one terminal token at a time.

    The engine is deliberately independent of English. It does not decide
    what a user meant, invent a goal, or contain language-specific rules.
    Those responsibilities belong to interpretation and knowledge acquisition.
    This kernel applies supplied symbolic rules and preserves ambiguity instead
    of selecting a statistically preferred continuation.
    """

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
        premise_backend: str = "engine",
    ) -> None:
        if not isinstance(goal, Expression):
            raise TypeError("A continuation goal must be an Expression.")
        if (
            isinstance(maximum_expansions, bool)
            or not isinstance(maximum_expansions, int)
            or maximum_expansions < 1
        ):
            raise ValueError("Maximum expansions must be a positive integer.")
        if (
            isinstance(maximum_depth, bool)
            or not isinstance(maximum_depth, int)
            or maximum_depth < 1
        ):
            raise ValueError("Maximum depth must be a positive integer.")

        self._rules = tuple(rules)
        if any(not isinstance(rule, SequenceRewriteRule) for rule in self._rules):
            raise TypeError("Rules must be SequenceRewriteRule instances.")

        if knowledge is not None and not isinstance(knowledge, InferenceEngine):
            raise TypeError("Knowledge must be an InferenceEngine instance.")
        if stream is not None and not isinstance(stream, TokenStream):
            raise TypeError("Stream must be a TokenStream instance.")

        if rule_provider is not None and not callable(rule_provider):
            raise TypeError("Rule provider must be callable.")
        if premise_backend not in ("engine", "ir"):
            raise ValueError("Premise backend must be 'engine' or 'ir'.")

        self._maximum_expansions = maximum_expansions
        self._maximum_depth = maximum_depth
        self._knowledge = knowledge
        self._rule_provider = rule_provider
        # The IR backend snapshots the knowledge base when the continuation is created.
        # Facts or rules added to the engine afterwards are not seen by this continuation.
        self._premise_executor: IRExecutor | None = None
        if premise_backend == "ir" and knowledge is not None:
            self._premise_executor = IRExecutor(IRBuilder().build(knowledge.facts(), knowledge.rules()))
        self.stream = stream if stream is not None else TokenStream()
        self._branches: tuple[_Branch, ...] = (_Branch((goal,), ()),)
        self._generated: tuple[Token, ...] = ()
        self._completed = False

    @property
    def generated(self) -> tuple[Token, ...]:
        """Return the terminal symbols already emitted by this continuation."""
        return self._generated

    @property
    def is_complete(self) -> bool:
        return self._completed

    def inspect_next(self) -> ContinuationDecision:
        """Inspect all successful derivations without changing continuation state."""
        if self._completed:
            return ContinuationDecision("complete")

        budget = [0]
        paths: list[_Path] = []
        truncated = False

        for branch in self._branches:
            branch_paths, branch_truncated = self._derive_first(
                branch,
                frozenset(),
                0,
                budget,
            )
            paths.extend(branch_paths)
            truncated = truncated or branch_truncated

        if truncated:
            return ContinuationDecision(
                "limit",
                derivations=len(paths),
            )

        if not paths:
            return ContinuationDecision("blocked")

        grouped: dict[str | None, list[_Branch]] = {}
        for path in paths:
            key = path.token.value if path.token is not None else None
            grouped.setdefault(key, []).append(path.branch)

        if len(grouped) > 1:
            alternatives = tuple(
                "<complete>" if value is None else value
                for value in grouped
            )
            return ContinuationDecision(
                "ambiguous",
                alternatives=alternatives,
                derivations=len(paths),
                proofs=tuple(path.branch.proof for path in paths),
            )

        value, branches = next(iter(grouped.items()))
        proofs = tuple(branch.proof for branch in branches)
        if value is None:
            return ContinuationDecision(
                "complete",
                derivations=len(paths),
                proofs=proofs,
            )

        return ContinuationDecision(
            "ready",
            token=Token(value),
            derivations=len(paths),
            proofs=proofs,
        )

    def predict_next_token(self) -> ContinuationDecision:
        """Inspect the next-token decision without changing the stream or state."""
        return self.inspect_next()

    def advance(self) -> ContinuationDecision:
        """Commit exactly one justified token to the shared stream."""
        decision = self.predict_next_token()

        if decision.status == "ready":
            selected = decision.token
            if selected is None:
                raise RuntimeError("A ready continuation must contain a token.")

            next_branches: list[_Branch] = []
            budget = [0]
            paths: list[_Path] = []
            for branch in self._branches:
                branch_paths, truncated = self._derive_first(
                    branch,
                    frozenset(),
                    0,
                    budget,
                )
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

    def _derive_first(
        self,
        branch: _Branch,
        ancestors: frozenset[Expression],
        depth: int,
        budget: list[int],
    ) -> tuple[list[_Path], bool]:
        if not branch.pending:
            return [_Path(None, branch)], False

        if depth >= self._maximum_depth:
            return [], True

        first, remainder = branch.pending[0], branch.pending[1:]
        if isinstance(first, Terminal):
            value = first.value
            if isinstance(value, Variable):
                return [], False
            return [
                _Path(
                    Token(value),
                    _Branch(remainder, branch.proof),
                )
            ], False

        if first in ancestors:
            return [], False

        paths: list[_Path] = []
        truncated = False
        next_ancestors = ancestors | {first}

        available_rules = self._rules
        if self._rule_provider is not None:
            provided = tuple(self._rule_provider(first))
            if any(not isinstance(rule, SequenceRewriteRule) for rule in provided):
                raise TypeError("A rule provider must return SequenceRewriteRule instances.")
            available_rules = (*available_rules, *provided)

        for rule in available_rules:
            substitution = _unify(rule.pattern, first, {})
            if substitution is None:
                continue

            substitutions = self._solve_premises(rule.premises, substitution)
            for resolved_substitution in substitutions:
                budget[0] += 1
                if budget[0] > self._maximum_expansions:
                    return paths, True

                replacement = tuple(
                    _substitute_symbol(symbol, resolved_substitution)
                    for symbol in rule.replacement
                )
                expanded = _Branch(
                    (*replacement, *remainder),
                    (*branch.proof, _proof_step(rule, resolved_substitution)),
                )
                child_paths, child_truncated = self._derive_first(
                    expanded,
                    next_ancestors,
                    depth + 1,
                    budget,
                )
                paths.extend(child_paths)
                truncated = truncated or child_truncated

        return paths, truncated

    def _solve_premises(
        self,
        premises: tuple[Atom, ...],
        initial: Substitution,
    ) -> tuple[Substitution, ...]:
        if not premises:
            return (dict(initial),)
        if self._knowledge is None:
            return ()

        solutions: list[Substitution] = [dict(initial)]
        for premise in premises:
            next_solutions: list[Substitution] = []
            for substitution in solutions:
                query_text = _instantiate_atom(premise, substitution)
                if query_text is None:
                    continue
                if self._premise_executor is not None:
                    query_atom = _instantiate_query_atom(premise, substitution)
                    answers = self._premise_executor.query(query_atom)
                else:
                    answers = self._knowledge.query(query_text)

                for answer in answers:
                    merged = dict(substitution)
                    valid = True
                    for variable, value in answer.items():
                        name = variable.removeprefix("?")
                        resolved = _unify(Variable(name), value, merged)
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


def _proof_step(rule: SequenceRewriteRule, substitution: Substitution) -> str:
    bindings = ", ".join(
        f"{name}={_walk_term(value, substitution)!r}"
        for name, value in sorted(substitution.items())
    )
    premises = ", ".join(
        query
        for premise in rule.premises
        if (query := _instantiate_atom(premise, substitution)) is not None
    )
    detail = f" [{bindings}]" if bindings else ""
    support = f" if {premises}" if premises else ""
    return f"{rule.name}{detail}{support}"


def _instantiate_atom(atom: Atom, substitution: Substitution) -> str | None:
    arguments: list[str] = []
    for argument in atom.arguments:
        if argument.startswith("?"):
            value = _walk_term(Variable(argument[1:]), substitution)
            if isinstance(value, Variable):
                arguments.append(f"?{value.name}")
            elif isinstance(value, str):
                arguments.append(value)
            else:
                return None
        else:
            arguments.append(argument)
    return f"{atom.predicate}({', '.join(arguments)})"


def _instantiate_query_atom(atom: Atom, substitution: Substitution) -> Atom:
    """Build the premise query as an Atom, matching ``_instantiate_atom``'s argument resolution."""
    arguments: list[str] = []
    for argument in atom.arguments:
        if argument.startswith("?"):
            value = _walk_term(Variable(argument[1:]), substitution)
            if isinstance(value, Variable):
                arguments.append(f"?{value.name}")
            elif isinstance(value, str):
                arguments.append(value)
            else:
                raise TypeError("A premise argument must resolve to a term or variable.")
        else:
            arguments.append(argument)
    return Atom(atom.predicate, tuple(arguments))


def _variables(expression: Expression) -> set[str]:
    result: set[str] = set()
    for argument in expression.arguments:
        if isinstance(argument, Variable):
            result.add(argument.name)
        elif isinstance(argument, Expression):
            result.update(_variables(argument))
    return result


def _unify(
    pattern: Term,
    value: Term,
    substitution: Substitution,
) -> Substitution | None:
    pattern = _walk_term(pattern, substitution)
    value = _walk_term(value, substitution)

    if isinstance(pattern, Variable):
        if pattern == value:
            return dict(substitution)
        if _contains_variable(value, pattern.name):
            return None
        updated = dict(substitution)
        updated[pattern.name] = value
        return updated

    if isinstance(pattern, Expression):
        if not isinstance(value, Expression):
            return None
        if pattern.name != value.name or len(pattern.arguments) != len(value.arguments):
            return None

        current = dict(substitution)
        for pattern_argument, value_argument in zip(pattern.arguments, value.arguments):
            current = _unify(pattern_argument, value_argument, current)
            if current is None:
                return None
        return current

    if isinstance(value, Variable):
        return None

    return dict(substitution) if pattern == value else None


def _walk_term(term: Term, substitution: Substitution) -> Term:
    seen: set[str] = set()
    while isinstance(term, Variable) and term.name in substitution:
        if term.name in seen:
            return term
        seen.add(term.name)
        term = substitution[term.name]
    if isinstance(term, Expression):
        return Expression(
            term.name,
            tuple(_walk_term(argument, substitution) for argument in term.arguments),
        )
    return term


def _contains_variable(term: Term, name: str) -> bool:
    if isinstance(term, Variable):
        return term.name == name
    if isinstance(term, Expression):
        return any(_contains_variable(argument, name) for argument in term.arguments)
    return False


def _substitute_term(term: Term, substitution: Substitution) -> Term:
    value = _walk_term(term, substitution)
    if isinstance(value, Variable):
        raise ValueError(f"Unbound variable in replacement: {value.name}")
    return value


def _substitute_symbol(
    symbol: SequenceSymbol,
    substitution: Substitution,
) -> SequenceSymbol:
    if isinstance(symbol, Terminal):
        if isinstance(symbol.value, Variable):
            value = _substitute_term(symbol.value, substitution)
            if not isinstance(value, str):
                raise TypeError("A terminal variable must resolve to a string.")
            return Terminal(value)
        return symbol

    value = _substitute_term(symbol, substitution)
    if not isinstance(value, Expression):
        raise TypeError("An expression replacement must remain an Expression.")
    return value
