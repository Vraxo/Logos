"""Data-driven symbolic parsing and world-grounded text continuation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from .continuation_backend import DEFAULT_BACKEND, create_continuation, validate_backend
from .inference import Atom, InferenceEngine
from .stream import TokenStream
from .symbolic_continuation import Expression, SequenceRewriteRule, SymbolicContinuation, Terminal
from .tokens import Token, render, tokenize_text


@dataclass(frozen=True, slots=True)
class LexicalEntry:
    word: str
    category: str
    meaning: Mapping[str, Any]
    continuation: bool = True


@dataclass(frozen=True, slots=True)
class Production:
    name: str
    left: str
    right: tuple[str, ...]
    meaning: Mapping[str, Any]
    constraints: tuple[Mapping[str, Any], ...] = ()
    continuation: bool = True


@dataclass(frozen=True, slots=True)
class ParseNode:
    symbol: str
    production: Production
    children: tuple[ParseNode | LexicalEntry, ...]


@dataclass(frozen=True, slots=True)
class LanguageDerivation:
    """A completed phrase interpretation and the world fact supporting it."""

    predicate: str
    subject: str
    object: str
    tense: str


@dataclass(frozen=True, slots=True)
class LanguageContinuationResult:
    """A supported next token, ambiguity, completion, or insufficient evidence."""

    status: str
    next_symbol: str | None = None
    alternatives: tuple[str, ...] = ()
    derivations: tuple[LanguageDerivation, ...] = ()
    generated_symbols: tuple[str, ...] = ()
    candidate_completions: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class LanguageInterpretation:
    """A compositional sentence meaning supported by the world model."""

    meaning: Mapping[str, Any]
    derivation: LanguageDerivation | None
    derivations: tuple[LanguageDerivation, ...] = ()


@dataclass(frozen=True, slots=True)
class LanguageParsingResult:
    """Compositional meanings produced by grammar, before world-model verification."""

    status: str
    meanings: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class LanguageUnderstandingResult:
    """The result of verifying parsed sentence meanings against world knowledge."""

    status: str
    interpretations: tuple[LanguageInterpretation, ...] = ()


@dataclass(frozen=True, slots=True)
class LanguageQuestionResult:
    """Answers resolved by binding an unknown semantic argument to world facts."""

    status: str
    answers: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LanguageTruthResult:
    """Truth status resolved from explicit positive and negative world facts."""

    status: str
    derivations: tuple[LanguageDerivation, ...] = ()


class SymbolicLanguageContinuation:
    """Continue raw text using predeclared grammar, lexical data and world facts.

    Nothing is learned or updated at runtime. The grammar and lexicon are
    declarative data, while this class supplies general parsing, semantic
    composition, frame resolution and world-model lookup operations.
    """

    def __init__(
        self,
        knowledge: Mapping[str, Any] | None = None,
        *,
        inference: InferenceEngine | None = None,
        continuation_backend: str = DEFAULT_BACKEND,
    ) -> None:
        if knowledge is None:
            knowledge = self._load_default_knowledge()
        self._continuation_backend = validate_backend(continuation_backend)
        if inference is not None and not isinstance(inference, InferenceEngine):
            raise TypeError("Language knowledge must be an InferenceEngine.")
        self.knowledge = inference if inference is not None else InferenceEngine()
        productions, _, lexicon = self._read_knowledge(knowledge)
        self._start_symbol = self._require_string(knowledge, "start_symbol")
        self._capture_rules = knowledge.get("captures", {})
        self._prefix_candidates: tuple[tuple[str, ...], ...] = ()
        self._cache_engine = self.knowledge
        self._cache_revision = self.knowledge.revision
        self._production_cache: dict[tuple[str, bool], tuple[Production, ...]] = {}
        self._lexical_cache: dict[tuple[str, str | None, bool], tuple[LexicalEntry, ...]] = {}
        self.knowledge.add_fact_atom(Atom("language_start_symbol", (self._start_symbol,)))

        for production in productions:
            payload = json.dumps(
                {
                    "right": production.right,
                    "meaning": production.meaning,
                    "constraints": production.constraints,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            self.knowledge.add_fact_atom(
                Atom(
                    "grammar_production",
                    (
                        production.left,
                        production.name,
                        payload,
                        "true" if production.continuation else "false",
                    ),
                )
            )

        for entries in lexicon.values():
            for entry in entries:
                payload = json.dumps(
                    entry.meaning,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                self.knowledge.add_fact_atom(
                    Atom(
                        "lexical_entry",
                        (
                            entry.word,
                            entry.category,
                            payload,
                            "true" if entry.continuation else "false",
                        ),
                    )
                )

        for frame in knowledge.get("verb_frames", ()):
            verb = self._require_string(frame, "verb")
            complement_kind = self._require_string(frame, "complement_kind")
            preposition = str(frame.get("preposition", "")).casefold() or "__none__"
            frame_property = str(frame.get("property", "")).casefold() or "__none__"
            predicate = self._require_string(frame, "predicate")
            payload = json.dumps(
                frame,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            self.knowledge.add_fact_atom(
                Atom(
                    "verb_frame",
                    (
                        verb,
                        complement_kind,
                        preposition,
                        frame_property,
                        predicate,
                        payload,
                    ),
                )
            )
        for fact in knowledge.get("world_facts", ()):
            predicate = self._require_string(fact, "predicate")
            subject = self._require_string(fact, "subject")
            object_value = self._require_string(fact, "object")
            self.knowledge.add_fact_atom(Atom(predicate, (subject, object_value)))

        for fact in knowledge.get("world_negative_facts", ()):
            predicate = self._require_string(fact, "predicate")
            subject = self._require_string(fact, "subject")
            object_value = self._require_string(fact, "object")
            self.knowledge.add_fact_atom(
                Atom("world_negative", (predicate, subject, object_value))
            )

        if not self._productions_for_symbol(self._start_symbol):
            raise ValueError("The start symbol must have at least one production.")

    @classmethod
    def _load_default_knowledge(cls) -> Mapping[str, Any]:
        directory = Path(__file__).parent
        with (directory / "english_core.json").open("r", encoding="utf-8") as file:
            language = json.load(file)
        with (directory / "world_core.json").open("r", encoding="utf-8") as file:
            world = json.load(file)

        if not isinstance(language, dict):
            raise ValueError("The language knowledge file must contain an object.")
        if not isinstance(world, dict) or not isinstance(world.get("facts"), list):
            raise ValueError("The world knowledge file must contain a facts array.")

        language["world_facts"] = world["facts"]
        language["world_negative_facts"] = world.get("negative_facts", [])
        return language

    @classmethod
    def _read_knowledge(
        cls,
        knowledge: Mapping[str, Any],
    ) -> tuple[
        tuple[Production, ...],
        dict[str, tuple[Production, ...]],
        dict[str, tuple[LexicalEntry, ...]],
    ]:
        productions: list[Production] = []
        by_left: dict[str, list[Production]] = {}
        for item in knowledge.get("productions", ()):
            production = Production(
                cls._require_string(item, "name"),
                cls._require_string(item, "left"),
                tuple(cls._require_string_value(symbol, "production symbol") for symbol in item.get("right", ())),
                cls._require_mapping(item.get("meaning"), "production meaning"),
                tuple(
                    cls._require_mapping(constraint, "production constraint")
                    for constraint in item.get("constraints", ())
                ),
                bool(item.get("continuation", True)),
            )
            if not production.right:
                raise ValueError("Empty productions are not supported.")
            productions.append(production)
            by_left.setdefault(production.left, []).append(production)

        lexicon: dict[str, list[LexicalEntry]] = {}
        for item in knowledge.get("lexicon", ()):
            word = cls._require_string(item, "word").casefold()
            category = cls._require_string(item, "category")
            meaning = cls._require_mapping(item.get("meaning"), "lexical meaning")
            lexicon.setdefault(word, []).append(
                LexicalEntry(word, category, meaning, bool(item.get("continuation", True)))
            )

        if not productions or not lexicon:
            raise ValueError("Language knowledge requires productions and lexical entries.")

        return (
            tuple(productions),
            {key: tuple(value) for key, value in by_left.items()},
            {key: tuple(value) for key, value in lexicon.items()},
        )

    def parse_text(self, text: str) -> LanguageParsingResult:
        """Compose sentence meaning from grammar without requiring a matching fact."""
        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        tokens = tuple(token.value for token in tokenize_text(text))
        if not tokens:
            return LanguageParsingResult("empty")

        nodes = self._parse_full(tokens)
        if not nodes:
            return LanguageParsingResult("unrecognized")

        meanings: list[Mapping[str, Any]] = []
        supported_kinds = {"clause", "yes_no_question", "wh_question", "logical_compound", "action_sequence", "property_conjunction", "yes_no_property_conjunction", "wh_property_conjunction", "confirmation_response", "uncertainty_response", "ambiguity_response", "action_request"}
        for node in nodes:
            meaning = self._evaluate(node)
            if not isinstance(meaning, Mapping) or meaning.get("kind") not in supported_kinds:
                continue
            if any(existing == meaning for existing in meanings):
                continue
            meanings.append(dict(meaning))

        if not meanings:
            return LanguageParsingResult("unsupported")
        if len(meanings) > 1:
            return LanguageParsingResult("ambiguous", tuple(meanings))
        return LanguageParsingResult("complete", tuple(meanings))

    def understand_text(self, text: str) -> LanguageUnderstandingResult:
        """Parse a sentence, then verify its proposition against world knowledge."""
        parsed = self.parse_text(text)
        return self.understand_meanings(parsed.meanings, status=parsed.status)

    def understand_meanings(
        self,
        meanings: tuple[Mapping[str, Any], ...],
        *,
        status: str = "complete",
    ) -> LanguageUnderstandingResult:
        """Ground already-composed meanings without parsing the surface text again."""
        if not meanings:
            return LanguageUnderstandingResult(status)

        interpretations: list[LanguageInterpretation] = []
        for meaning in meanings:
            if meaning.get("kind") == "logical_compound":
                truth = self.evaluate_meanings((meaning,))
                if truth.status != "true":
                    continue
                derivation = truth.derivations[0] if truth.derivations else None
                interpretations.append(
                    LanguageInterpretation(meaning, derivation, truth.derivations)
                )
                continue

            if meaning.get("kind") not in {"clause", "yes_no_question"}:
                continue

            clause_meaning = dict(meaning)
            clause_meaning["kind"] = "clause"
            derivation = self._derivation_for_meaning(clause_meaning)
            if derivation is None:
                continue
            interpretations.append(LanguageInterpretation(meaning, derivation, (derivation,)))

        if not interpretations:
            return LanguageUnderstandingResult("unsupported")
        if len(interpretations) > 1:
            return LanguageUnderstandingResult("ambiguous", tuple(interpretations))
        return LanguageUnderstandingResult("complete", tuple(interpretations))

    def evaluate_meanings(
        self,
        meanings: tuple[Mapping[str, Any], ...],
    ) -> LanguageTruthResult:
        """Evaluate parsed propositions under an explicit open-world fact model."""
        if not meanings:
            return LanguageTruthResult("unknown")

        results = tuple(self._evaluate_meaning(meaning) for meaning in meanings)
        statuses = {result.status for result in results}
        derivations = tuple(
            dict.fromkeys(
                derivation
                for result in results
                for derivation in result.derivations
            )
        )
        if len(statuses) != 1:
            return LanguageTruthResult("ambiguous", derivations)
        return LanguageTruthResult(next(iter(statuses)), derivations)

    def _evaluate_meaning(
        self,
        meaning: Mapping[str, Any],
    ) -> LanguageTruthResult:
        """Evaluate one proposition, recursively composing logical connectives."""
        if meaning.get("kind") == "logical_compound":
            operands = meaning.get("operands")
            if not isinstance(operands, list) or not operands:
                return LanguageTruthResult("unknown")
            if any(not isinstance(operand, Mapping) for operand in operands):
                return LanguageTruthResult("unknown")

            results = tuple(
                self._evaluate_meaning(operand)
                for operand in operands
            )
            statuses = tuple(result.status for result in results)
            operator = meaning.get("operator")

            if operator == "and":
                if "false" in statuses:
                    return LanguageTruthResult("false")
                if "ambiguous" in statuses:
                    return LanguageTruthResult("ambiguous")
                if not all(status == "true" for status in statuses):
                    return LanguageTruthResult("unknown")
            elif operator == "or":
                if "true" in statuses:
                    derivations = tuple(
                        dict.fromkeys(
                            derivation
                            for result in results
                            if result.status == "true"
                            for derivation in result.derivations
                        )
                    )
                    return LanguageTruthResult("true", derivations)
                if "ambiguous" in statuses:
                    return LanguageTruthResult("ambiguous")
                if not all(status == "false" for status in statuses):
                    return LanguageTruthResult("unknown")
                return LanguageTruthResult("false")
            elif operator == "implies" and len(statuses) == 2:
                antecedent, consequent = statuses
                if antecedent == "false" or consequent == "true":
                    return LanguageTruthResult(
                        "true",
                        results[1].derivations if consequent == "true" else (),
                    )
                if "ambiguous" in statuses:
                    return LanguageTruthResult("ambiguous")
                if antecedent == "true" and consequent == "false":
                    return LanguageTruthResult("false")
                return LanguageTruthResult("unknown")
            else:
                return LanguageTruthResult("unknown")

            derivations = tuple(
                dict.fromkeys(
                    derivation
                    for result in results
                    for derivation in result.derivations
                )
            )
            return LanguageTruthResult("true", derivations)

        fact = self._fact_for_meaning(meaning)
        if fact is None:
            return LanguageTruthResult("unknown")

        predicate, subject, object_value, tense = fact
        positive = self._has_world_fact(predicate, subject, object_value)
        negative = self._has_negative_world_fact(predicate, subject, object_value)
        if positive and negative:
            return LanguageTruthResult("ambiguous")

        verb_phrase = meaning.get("verb_phrase")
        if isinstance(verb_phrase, Mapping) and verb_phrase.get("polarity") == "negative":
            if positive:
                return LanguageTruthResult("false")
            if negative:
                return LanguageTruthResult(
                    "true",
                    (LanguageDerivation(predicate, subject, object_value, tense),),
                )
            return LanguageTruthResult("unknown")

        if positive:
            return LanguageTruthResult(
                "true",
                (LanguageDerivation(predicate, subject, object_value, tense),),
            )
        if negative:
            return LanguageTruthResult("false")
        return LanguageTruthResult("unknown")

    @classmethod
    def _instantiate_template(
        cls,
        template: Any,
        slots: Mapping[str, Any],
    ) -> Any:
        """Instantiate a declarative semantic frame template with bound arguments."""
        if isinstance(template, Mapping):
            if set(template) == {"slot"}:
                slot = template.get("slot")
                if not isinstance(slot, str) or slot not in slots:
                    return None
                return slots[slot]
            if set(template) == {"default"}:
                return template["default"]
            return {
                key: cls._instantiate_template(value, slots)
                for key, value in template.items()
            }
        if isinstance(template, list):
            return [cls._instantiate_template(value, slots) for value in template]
        return template

    def answer_question(self, text: str) -> LanguageQuestionResult | None:
        """Parse and resolve a declared wh-question through its semantic argument slot."""
        if not isinstance(text, str):
            raise TypeError("Question text must be a string.")

        parsed = self.parse_text(text)
        questions = [
            meaning for meaning in parsed.meanings
            if meaning.get("kind") == "wh_question"
        ]
        tokens = self._normalize(text)
        if not questions:
            if tokens and any(
                entry.category == "WhQuestionWord"
                for entry in self._lexical_entries_for("WhQuestionWord", tokens[0])
            ):
                return LanguageQuestionResult("unknown")
            return None
        if len(questions) != 1:
            return LanguageQuestionResult("ambiguous")
        return self.answer_question_meaning(questions[0])

    def answer_question_meaning(
        self,
        meaning: Mapping[str, Any],
    ) -> LanguageQuestionResult:
        """Resolve a parsed wh-question meaning after discourse references are bound."""
        if meaning.get("kind") != "wh_question":
            return LanguageQuestionResult("unsupported")

        subject_meaning = meaning.get("subject")
        verb_phrase = meaning.get("verb_phrase")
        if not isinstance(subject_meaning, Mapping) or not isinstance(verb_phrase, Mapping):
            return LanguageQuestionResult("unsupported")
        subject = subject_meaning.get("value")
        verb = verb_phrase.get("lemma")
        if not isinstance(subject, str) or not isinstance(verb, str):
            return LanguageQuestionResult("unsupported")

        query_frame = meaning.get("query_frame")
        answers: set[str] = set()
        query_property = meaning.get("property")
        for frame_key, predicate, frame in self._verb_frame_records(verb):
            frame_verb, complement_kind, preposition, frame_property = frame_key
            if query_frame is not None and query_frame != complement_kind:
                continue
            if query_property is not None and frame_property != query_property:
                continue

            for answer in self.knowledge.query_atom(
                Atom(predicate, (subject, "?object"))
            ):
                fact_object = answer["?object"]
                complement = self._instantiate_template(
                    frame.get("answer_template"),
                    {"object": fact_object},
                )
                if not isinstance(complement, Mapping):
                    continue

                clause = {
                    "kind": "clause",
                    "subject": dict(subject_meaning),
                    "verb_phrase": {
                        "kind": "verb_phrase",
                        "lemma": verb,
                        "tense": verb_phrase.get("tense"),
                        "complement": complement,
                    },
                    "ending": {
                        "kind": "terminal_punctuation",
                        "mark": ".",
                        "sentence_type": "declarative",
                    },
                }
                realization = self.generate_from_meaning(clause)
                if realization.status == "complete":
                    answer = render(Token(symbol) for symbol in realization.generated_symbols)
                    answers.add(answer[:1].upper() + answer[1:])

        ordered = tuple(sorted(answers))
        if not ordered:
            return LanguageQuestionResult("unknown")
        if len(ordered) > 1:
            return LanguageQuestionResult("ambiguous", ordered)
        return LanguageQuestionResult("complete", ordered)

    def continue_text(self, prefix: str) -> LanguageContinuationResult:
        """Continue raw text through the same stream operation used by dialogue."""
        if not isinstance(prefix, str):
            raise TypeError("Prefix must be a string.")

        stream = TokenStream()
        stream.append(Token("<assistant>"))
        stream.append_many(tokenize_text(prefix))
        return self.continue_sequence(stream)

    def generate_text(self, prefix: str, *, max_tokens: int = 32) -> LanguageContinuationResult:
        """Generate a supported suffix until the symbolic process reaches a stop state."""
        if not isinstance(prefix, str):
            raise TypeError("Prefix must be a string.")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("Maximum generated tokens must be a positive integer.")

        stream = TokenStream()
        stream.append(Token("<assistant>"))
        stream.append_many(tokenize_text(prefix))
        generated: list[str] = []
        for _ in range(max_tokens):
            result = self.continue_sequence(stream)
            if result.status != "proposed" or result.next_symbol is None:
                candidates = tuple(
                    (*generated, *candidate)
                    for candidate in result.candidate_completions
                )
                return LanguageContinuationResult(
                    result.status,
                    alternatives=result.alternatives,
                    derivations=result.derivations,
                    generated_symbols=tuple(generated),
                    candidate_completions=candidates,
                )
            generated.append(result.next_symbol)
            stream.append(Token(result.next_symbol))

        result = self.continue_sequence(stream)
        status = result.status if result.status != "proposed" else "generation_limit"
        candidates = tuple(
            (*generated, *candidate)
            for candidate in result.candidate_completions
        )
        return LanguageContinuationResult(
            status,
            alternatives=result.alternatives,
            derivations=result.derivations,
            generated_symbols=tuple(generated),
            candidate_completions=candidates,
        )

    def generate_from_meaning(
        self,
        meaning: Mapping[str, Any],
    ) -> LanguageContinuationResult:
        """Realize a complete symbolic meaning through the declared grammar."""
        target = self._require_mapping(meaning, "generation meaning")
        budget: list[Any] = [0, False]
        trees = self._realize_symbol(self._start_symbol, target, set(), budget)
        if budget[1]:
            return LanguageContinuationResult("limited")

        candidates: dict[tuple[str, ...], tuple[LanguageDerivation, ...]] = {}
        for tree in trees:
            symbols = self._surface_symbols(tree)
            derivations = self._supported_derivations(symbols)
            if derivations:
                candidates[symbols] = derivations

        if not candidates:
            return LanguageContinuationResult("underdetermined")

        ordered = tuple(sorted(candidates))
        derivations = tuple(
            dict.fromkeys(
                derivation
                for candidate in ordered
                for derivation in candidates[candidate]
            )
        )
        if len(ordered) > 1:
            return LanguageContinuationResult(
                "ambiguous",
                alternatives=tuple(sorted({candidate[0] for candidate in ordered if candidate})),
                derivations=derivations,
                candidate_completions=ordered,
            )

        return LanguageContinuationResult(
            "complete",
            derivations=candidates[ordered[0]],
            generated_symbols=ordered[0],
        )

    @property
    def prefix_candidates(self) -> tuple[tuple[str, ...], ...]:
        """Full unresolved suffixes from the most recent prefix ambiguity."""
        return self._prefix_candidates

    @property
    def continuation_backend(self) -> str:
        """Name of the kernel used for prefix continuation: ``"python"`` or ``"ir"``."""
        return self._continuation_backend

    def continuation_for_prefix(
        self,
        stream: TokenStream,
    ) -> SymbolicContinuation:
        """Create a next-token continuation whose context is the active stream prefix."""
        if not isinstance(stream, TokenStream):
            raise TypeError("Prefix continuation requires a TokenStream.")
        self._prefix_candidates = ()
        return create_continuation(
            self._continuation_backend,
            Expression("LanguagePrefix"),
            (),
            stream=stream,
            rule_provider=lambda expression: self._prefix_rules_for(expression, stream),
        )

    def _prefix_rules_for(
        self,
        expression: Expression,
        stream: TokenStream,
    ) -> tuple[SequenceRewriteRule, ...]:
        """Derive only the next justified token from the active assistant prefix."""
        if expression != Expression("LanguagePrefix"):
            return ()

        values = stream.values()
        assistant_start = max(
            (index for index, value in enumerate(values) if value == "<assistant>"),
            default=-1,
        )
        user_start = max(
            (index for index, value in enumerate(values) if value == "<user>"),
            default=-1,
        )
        if assistant_start < 0 or assistant_start < user_start:
            return ()

        prefix_values = tuple(
            value
            for value in values[assistant_start + 1:]
            if value != "</turn>"
        )
        if not prefix_values:
            return ()

        prefix = render(Token(value) for value in prefix_values)
        result = self._continue_tokens(self._normalize(prefix))

        if result.status == "complete":
            self._prefix_candidates = ()
            return (
                SequenceRewriteRule(
                    "complete-supported-prefix",
                    expression,
                    (Terminal("</turn>"),),
                ),
            )

        if result.status == "proposed" and result.next_symbol is not None:
            self._prefix_candidates = ()
            return (
                SequenceRewriteRule(
                    "next-supported-prefix-symbol",
                    expression,
                    (
                        Terminal(result.next_symbol),
                        expression,
                    ),
                ),
            )

        if result.status == "ambiguous":
            self._prefix_candidates = result.candidate_completions
            alternatives = result.alternatives
            if not alternatives:
                alternatives = tuple(sorted({
                    candidate[0]
                    for candidate in result.candidate_completions
                    if candidate
                }))
            return tuple(
                SequenceRewriteRule(
                    f"ambiguous-prefix-symbol-{index}",
                    expression,
                    (Terminal(symbol), expression),
                )
                for index, symbol in enumerate(alternatives)
            )

        return ()

    def continuation_for_meaning(
        self,
        meaning: Mapping[str, Any],
        *,
        stream: TokenStream | None = None,
    ) -> SymbolicContinuation:
        """Create a lazy grammar-backed continuation for one semantic meaning."""
        target = self._require_mapping(meaning, "generation meaning")
        serialized = json.dumps(target, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        goal = Expression("LanguageResponse", (serialized,))
        return SymbolicContinuation(
            goal,
            (),
            stream=stream,
            rule_provider=self._language_rules_for,
        )

    def generation_rules_for(
        self,
        expression: Expression,
    ) -> tuple[SequenceRewriteRule, ...]:
        """Expose the grammar's lazy expansions to the shared continuation kernel."""
        if not isinstance(expression, Expression):
            raise TypeError("Language generation requires an Expression.")
        return self._language_rules_for(expression)

    def _language_rules_for(
        self,
        expression: Expression,
    ) -> tuple[SequenceRewriteRule, ...]:
        """Expand one grammar symbol from its meaning, without building a full tree."""
        if expression.name == "LanguageResponse" and len(expression.arguments) == 1:
            serialized = expression.arguments[0]
            if not isinstance(serialized, str):
                return ()
            try:
                json.loads(serialized)
            except json.JSONDecodeError:
                return ()
            language_symbol = Expression(
                "LanguageSymbol",
                (self._start_symbol, serialized, "initial"),
            )
            return (
                SequenceRewriteRule(
                    "language-response-boundary",
                    expression,
                    (
                        Terminal("<assistant>"),
                        language_symbol,
                        Terminal("</turn>"),
                    ),
                ),
            )

        if expression.name != "LanguageSymbol" or len(expression.arguments) != 3:
            return ()

        symbol, serialized, capitalization = expression.arguments
        if (
            not isinstance(symbol, str)
            or not isinstance(serialized, str)
            or capitalization not in {"initial", "normal"}
        ):
            return ()
        try:
            target = json.loads(serialized)
        except json.JSONDecodeError:
            return ()

        productions = self._productions_for_symbol(symbol)
        if not productions:
            if not isinstance(target, Mapping):
                return ()
            rules: list[SequenceRewriteRule] = []
            for index, entry in enumerate(self._lexical_entries_for(symbol)):
                if not all(
                    entry.meaning.get(key) == value
                    for key, value in target.items()
                ):
                    continue
                surface = entry.word.capitalize() if capitalization == "initial" else entry.word
                rules.append(
                    SequenceRewriteRule(
                        f"lexical-{symbol}-{index}",
                        expression,
                        (Terminal(surface),),
                    )
                )
            return tuple(rules)

        rules = []
        for production in productions:
            child_targets: list[Any] = [None] * len(production.right)
            if not self._bind_semantic_template(
                production.meaning,
                target,
                child_targets,
            ):
                continue
            constrained_targets = self._constrained_child_targets(
                production,
                child_targets,
            )
            for variant_index, targets in enumerate(constrained_targets):
                replacement = tuple(
                    Expression(
                        "LanguageSymbol",
                        (
                            child_symbol,
                            json.dumps(
                                child_target if child_target is not None else {},
                                ensure_ascii=False,
                                sort_keys=True,
                                separators=(",", ":"),
                            ),
                            "initial" if capitalization == "initial" and index == 0 else "normal",
                        ),
                    )
                    for index, (child_symbol, child_target) in enumerate(
                        zip(production.right, targets)
                    )
                )
                rules.append(
                    SequenceRewriteRule(
                        f"grammar-{production.name}-{variant_index}",
                        expression,
                        replacement,
                    )
                )
        return tuple(rules)

    def _constrained_child_targets(
        self,
        production: Production,
        child_targets: list[Any],
    ) -> tuple[tuple[Any, ...], ...]:
        """Resolve local feature constraints and pass their bindings to child rules."""
        states: list[tuple[Any, ...]] = [tuple(child_targets)]
        for constraint in production.constraints:
            kind = self._require_string(constraint, "kind")
            if kind != "feature_match":
                raise ValueError(f"Unsupported production constraint: {kind}")

            left_index = constraint.get("left_child")
            right_index = constraint.get("right_child")
            if (
                isinstance(left_index, bool)
                or not isinstance(left_index, int)
                or not 0 <= left_index < len(child_targets)
                or isinstance(right_index, bool)
                or not isinstance(right_index, int)
                or not 0 <= right_index < len(child_targets)
            ):
                raise ValueError("A production constraint references an invalid child.")

            left_field = self._require_string(constraint, "left_field")
            right_field = self._require_string(constraint, "right_field")
            next_states: list[tuple[Any, ...]] = []
            for state in states:
                budget: list[Any] = [0, False]
                left_options = self._realize_symbol(
                    production.right[left_index],
                    state[left_index] if state[left_index] is not None else {},
                    set(),
                    budget,
                )
                right_options = self._realize_symbol(
                    production.right[right_index],
                    state[right_index] if state[right_index] is not None else {},
                    set(),
                    budget,
                )
                if budget[1]:
                    continue

                for left_option in left_options:
                    left_meaning = self._evaluate(left_option)
                    if not isinstance(left_meaning, Mapping):
                        continue
                    left_value = left_meaning.get(left_field)
                    if not isinstance(left_value, str):
                        continue

                    for right_option in right_options:
                        right_meaning = self._evaluate(right_option)
                        if not isinstance(right_meaning, Mapping):
                            continue
                        right_value = right_meaning.get(right_field)
                        if not isinstance(right_value, str):
                            continue
                        if (
                            left_value != "*"
                            and right_value != "*"
                            and left_value != right_value
                        ):
                            continue

                        updated = list(state)
                        updated[left_index] = self._merge_target_feature(
                            updated[left_index],
                            left_field,
                            left_value,
                        )
                        updated[right_index] = self._merge_target_feature(
                            updated[right_index],
                            right_field,
                            right_value,
                        )
                        next_states.append(tuple(updated))

            unique: dict[str, tuple[Any, ...]] = {}
            for state in next_states:
                key = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                unique.setdefault(key, state)
            states = list(unique.values())
            if not states:
                return ()

        return tuple(states)

    @staticmethod
    def _merge_target_feature(target: Any, field: str, value: str) -> Mapping[str, Any]:
        """Add a feature constraint to one child's partial semantic target."""
        merged = dict(target) if isinstance(target, Mapping) else {}
        existing = merged.get(field)
        if existing is not None and existing != value:
            raise ValueError(f"Conflicting semantic feature: {field}")
        merged[field] = value
        return merged

    def realize_meaning(
        self,
        meaning: Mapping[str, Any],
    ) -> LanguageContinuationResult:
        """Realize a semantic structure using grammar without asserting its truth."""
        target = self._require_mapping(meaning, "generation meaning")
        budget: list[Any] = [0, False]
        trees = self._realize_symbol(self._start_symbol, target, set(), budget)
        if budget[1]:
            return LanguageContinuationResult("limited")

        candidates = {
            self._surface_symbols(tree)
            for tree in trees
        }
        if not candidates:
            return LanguageContinuationResult("underdetermined")

        ordered = tuple(sorted(candidates))
        if len(ordered) > 1:
            return LanguageContinuationResult(
                "ambiguous",
                alternatives=tuple(sorted({candidate[0] for candidate in ordered if candidate})),
                candidate_completions=ordered,
            )

        return LanguageContinuationResult(
            "complete",
            generated_symbols=ordered[0],
        )

    def continue_sequence(self, stream: TokenStream) -> LanguageContinuationResult:
        """Continue a flat sequence, honoring its current speaker/turn boundary."""
        if not isinstance(stream, TokenStream):
            raise TypeError("Sequence continuation requires a TokenStream.")

        values = stream.values()
        if not values:
            return LanguageContinuationResult("underdetermined")

        structural = {"<user>", "<assistant>", "</turn>"}
        last_structural_index = max(
            (index for index, value in enumerate(values) if value in structural),
            default=-1,
        )

        if last_structural_index < 0:
            prefix_tokens = self._normalize(" ".join(values))
            return self._continue_tokens(prefix_tokens)

        last_structural = values[last_structural_index]
        if last_structural == "</turn>":
            previous_speaker = next(
                (
                    value
                    for value in reversed(values[:last_structural_index])
                    if value in ("<user>", "<assistant>")
                ),
                None,
            )
            if previous_speaker == "<user>":
                return LanguageContinuationResult(
                    "proposed",
                    next_symbol="<assistant>",
                )
            if previous_speaker == "<assistant>":
                return LanguageContinuationResult("complete")
            return LanguageContinuationResult("underdetermined")

        if last_structural == "<user>":
            return LanguageContinuationResult("underdetermined")

        prefix_tokens = self._normalize(" ".join(values[last_structural_index + 1:]))
        return self._continue_tokens(prefix_tokens)

    def _continue_tokens(
        self,
        prefix_tokens: tuple[str, ...],
    ) -> LanguageContinuationResult:
        """Apply grammar search and world-model constraints to the active text prefix."""
        if not prefix_tokens:
            return LanguageContinuationResult("underdetermined")

        complete = self._supported_derivations(prefix_tokens, continuation_only=True)
        if complete:
            return LanguageContinuationResult("complete", derivations=complete)

        completions, candidates, limited = self._find_completions(prefix_tokens)
        alternatives = tuple(sorted(completions))
        derivations = tuple(
            dict.fromkeys(
                derivation
                for values in completions.values()
                for derivation in values
            )
        )
        if limited:
            return LanguageContinuationResult(
                "limited",
                alternatives=alternatives,
                derivations=derivations,
                candidate_completions=candidates,
            )

        if not completions:
            return LanguageContinuationResult("underdetermined")

        if len(completions) > 1:
            preferred = self._preferred_unique_definite_determiner(completions)
            if preferred is not None:
                return LanguageContinuationResult(
                    "proposed",
                    next_symbol=preferred,
                    derivations=tuple(dict.fromkeys(completions[preferred])),
                )

            return LanguageContinuationResult(
                "ambiguous",
                alternatives=alternatives,
                derivations=derivations,
                candidate_completions=candidates,
            )

        word, word_derivations = next(iter(completions.items()))
        return LanguageContinuationResult(
            "proposed",
            next_symbol=word,
            derivations=tuple(dict.fromkeys(word_derivations)),
        )

    def _preferred_unique_definite_determiner(
        self,
        completions: Mapping[str, list[LanguageDerivation]],
    ) -> str | None:
        """Choose a definite form when all articles name the same unique fact."""
        if not completions:
            return None

        for word in completions:
            entries = self._lexical_entries_for("Determiner", word)
            if not any(entry.category == "Determiner" for entry in entries):
                return None

        meanings = {frozenset(derivations) for derivations in completions.values()}
        if len(meanings) != 1 or len(next(iter(meanings))) != 1:
            return None

        definite_words = [
            word
            for word in completions
            if any(
                entry.category == "Determiner"
                and entry.meaning.get("definiteness") == "definite"
                for entry in self._lexical_entries_for("Determiner", word)
            )
        ]
        return definite_words[0] if len(definite_words) == 1 else None

    def _realize_symbol(
        self,
        symbol: str,
        target: Any,
        active: set[tuple[str, str]],
        budget: list[Any],
    ) -> tuple[ParseNode | LexicalEntry, ...]:
        """Invert grammar meaning templates to find supported surface realizations."""
        budget[0] += 1
        if budget[0] > 10000:
            budget[1] = True
            return ()

        productions = self._productions_for_symbol(symbol)
        if not productions:
            if not isinstance(target, Mapping):
                return ()
            return tuple(
                entry
                for entry in self._lexical_entries_for(symbol)
                if all(entry.meaning.get(key) == value for key, value in target.items())
            )

        active_key = (symbol, repr(target))
        if active_key in active:
            return ()

        active.add(active_key)
        results: list[ParseNode] = []
        try:
            for production in productions:
                child_targets: list[Any] = [None] * len(production.right)
                if not self._bind_semantic_template(
                    production.meaning,
                    target,
                    child_targets,
                ):
                    continue

                states: list[tuple[ParseNode | LexicalEntry, ...]] = [()]
                for index, child_symbol in enumerate(production.right):
                    child_target = child_targets[index]
                    if child_target is None:
                        child_target = {}
                    options = self._realize_symbol(
                        child_symbol,
                        child_target,
                        active,
                        budget,
                    )
                    if not options:
                        states = []
                        break
                    states = [
                        (*state, option)
                        for state in states
                        for option in options
                    ]
                    if budget[1]:
                        states = []
                        break

                for children in states:
                    budget[0] += 1
                    if budget[0] > 10000:
                        budget[1] = True
                        break
                    if not self._satisfies_constraints(production, children):
                        continue
                    node = ParseNode(symbol, production, children)
                    if self._evaluate(node) == target:
                        results.append(node)
                if budget[1]:
                    break
        finally:
            active.remove(active_key)

        return tuple(results)

    def _bind_semantic_template(
        self,
        template: Any,
        target: Any,
        child_targets: list[Any],
    ) -> bool:
        """Bind a production's semantic template back to its child meanings."""
        if isinstance(template, Mapping):
            if "child" in template:
                index = template.get("child")
                if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(child_targets):
                    raise ValueError("A semantic child reference is outside the production.")
                field = template.get("field")
                current = child_targets[index]
                if field is None:
                    if current is None:
                        child_targets[index] = target
                        return True
                    return current == target
                if not isinstance(field, str) or not field:
                    raise ValueError("A semantic child field must be a non-empty string.")
                if current is None:
                    current = {}
                if not isinstance(current, Mapping):
                    return False
                merged = dict(current)
                if field in merged and merged[field] != target:
                    return False
                merged[field] = target
                child_targets[index] = merged
                return True

            if not isinstance(target, Mapping) or set(template) != set(target):
                return False
            return all(
                self._bind_semantic_template(value, target[key], child_targets)
                for key, value in template.items()
            )

        if isinstance(template, list):
            return (
                isinstance(target, list)
                and len(template) == len(target)
                and all(
                    self._bind_semantic_template(value, target[index], child_targets)
                    for index, value in enumerate(template)
                )
            )

        return template == target

    def _surface_symbols(
        self,
        node: ParseNode | LexicalEntry,
    ) -> tuple[str, ...]:
        if isinstance(node, LexicalEntry):
            return (node.word,)
        return tuple(
            symbol
            for child in node.children
            for symbol in self._surface_symbols(child)
        )

    def _find_completions(
        self,
        prefix: tuple[str, ...],
    ) -> tuple[
        dict[str, list[LanguageDerivation]],
        tuple[tuple[str, ...], ...],
        bool,
    ]:
        completions: dict[str, list[LanguageDerivation]] = {}
        candidates: list[tuple[str, ...]] = []
        visited: set[tuple[str, ...]] = set()
        budget = 0
        limited = False
        maximum_completion_tokens = 8
        maximum_search_states = 10000

        def search(tokens: tuple[str, ...], depth: int) -> None:
            nonlocal budget, limited
            if tokens in visited:
                return
            visited.add(tokens)

            derivations = self._supported_derivations(tokens, continuation_only=True)
            if derivations:
                suffix = tokens[len(prefix):]
                if suffix:
                    candidates.append(suffix)
                    completions.setdefault(suffix[0], []).extend(derivations)
                return

            expected = self._expected_categories(tokens)
            if not expected:
                return
            if depth >= maximum_completion_tokens:
                limited = True
                return

            def category_priority(category: str) -> tuple[int, str]:
                terminal = any(
                    entry.category == category
                    and entry.meaning.get("kind") == "terminal_punctuation"
                    for entry in self._lexical_entries_for(category, continuation_only=True)
                )
                return (0 if terminal else 1, category)

            for category in sorted(expected, key=category_priority):
                words = tuple(dict.fromkeys(
                    entry.word
                    for entry in self._lexical_entries_for(category, continuation_only=True)
                ))
                for word in words:
                    budget += 1
                    if budget > maximum_search_states:
                        limited = True
                        return
                    search((*tokens, word), depth + 1)
                    if limited:
                        return

        search(prefix, 0)
        return completions, tuple(sorted(set(candidates))), limited

    def _expected_categories(self, tokens: tuple[str, ...]) -> frozenset[str]:
        """Run Earley prediction/completion over a prefix and return its lexical frontier."""
        State = tuple[str, tuple[str, ...], int, int]
        chart: list[set[State]] = [set() for _ in range(len(tokens) + 1)]
        chart[0].add(("$start", (self._start_symbol,), 0, 0))
        expected: set[str] = set()

        for position in range(len(tokens) + 1):
            agenda = list(chart[position])
            processed: set[State] = set()
            cursor = 0

            while cursor < len(agenda):
                state = agenda[cursor]
                cursor += 1
                if state in processed:
                    continue
                processed.add(state)

                left, right, dot, origin = state
                if dot == len(right):
                    for parent in tuple(chart[origin]):
                        if parent[2] >= len(parent[1]) or parent[1][parent[2]] != left:
                            continue
                        advanced = (parent[0], parent[1], parent[2] + 1, parent[3])
                        if advanced not in chart[position]:
                            chart[position].add(advanced)
                            agenda.append(advanced)
                    continue

                symbol = right[dot]
                productions = self._productions_for_symbol(symbol, continuation_only=True)
                if productions:
                    has_and = any(
                        self._lexical_entries_for("AndWord", token, continuation_only=True)
                        for token in tokens
                    )
                    has_or = any(
                        self._lexical_entries_for("OrWord", token, continuation_only=True)
                        for token in tokens
                    )
                    for production in productions:
                        if "AndWord" in production.right and not has_and:
                            continue
                        if "OrWord" in production.right and not has_or:
                            continue
                        predicted = (production.left, production.right, 0, position)
                        if predicted not in chart[position]:
                            chart[position].add(predicted)
                            agenda.append(predicted)
                    continue

                if position == len(tokens):
                    expected.add(symbol)
                    continue

                if self._lexical_entries_for(symbol, tokens[position], continuation_only=True):
                    chart[position + 1].add(
                        (left, right, dot + 1, origin)
                    )

        return frozenset(expected)

    def _supported_derivations(
        self,
        tokens: tuple[str, ...],
        *,
        continuation_only: bool = False,
    ) -> tuple[LanguageDerivation, ...]:
        results = tuple(
            self._evaluate_meaning(self._evaluate(node))
            for node in self._parse_full(tokens, continuation_only=continuation_only)
        )
        if not results or any(result.status != "true" for result in results):
            return ()
        return tuple(dict.fromkeys(
            derivation
            for result in results
            for derivation in result.derivations
        ))

    def state_effect_for_meaning(
        self,
        meaning: Mapping[str, Any],
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]] | None:
        """Resolve a declarative state effect and its bound semantic slots."""
        fact = self._fact_for_meaning(meaning)
        if fact is None:
            return None

        predicate, subject, _, _ = fact
        verb_phrase = meaning.get("verb_phrase")
        if not isinstance(verb_phrase, Mapping):
            return None
        complement = verb_phrase.get("complement")
        if not isinstance(complement, Mapping):
            return None

        for frame_key, frame_predicate, frame in self._verb_frame_records():
            if frame_predicate != predicate:
                continue
            effect = frame.get("state_effect")
            if not isinstance(effect, Mapping):
                continue
            slots: dict[str, Any] = {"subject": subject}
            if not self._match_template(frame.get("answer_template"), complement, slots):
                continue
            return effect, slots

        return None

    def goal_effect_for_meaning(
        self,
        meaning: Mapping[str, Any],
    ) -> Mapping[str, Any] | None:
        """Resolve an action request into its declaratively specified goal effect."""
        if meaning.get("kind") != "action_request":
            return None

        action = meaning.get("action")
        if not isinstance(action, Mapping):
            return None
        verb = action.get("lemma")
        complement = action.get("complement")
        if not isinstance(verb, str) or not isinstance(complement, Mapping):
            return None

        complement_kind = complement.get("kind")
        for frame_key, _, frame in self._verb_frame_records(verb):
            if frame_key[1] != complement_kind:
                continue
            goal_template = frame.get("goal_effect")
            if not isinstance(goal_template, Mapping):
                continue

            slots: dict[str, Any] = {}
            if not self._match_template(
                frame.get("answer_template"),
                complement,
                slots,
            ):
                continue

            goal = self._instantiate_template(goal_template, slots)
            if isinstance(goal, Mapping) and isinstance(goal.get("kind"), str):
                return dict(goal)

        return None

    def _verb_frame_records(
        self,
        verb: str | None = None,
    ) -> tuple[tuple[tuple[str, str, str, str], str, Mapping[str, Any]], ...]:
        """Read declarative verb frames from the shared inference store."""
        pattern = (
            (verb, "?complement", "?preposition", "?property", "?predicate", "?payload")
            if verb is not None
            else ("?verb", "?complement", "?preposition", "?property", "?predicate", "?payload")
        )
        records = []
        for answer in self.knowledge.query_atom(Atom("verb_frame", pattern)):
            if verb is None:
                frame_verb = answer["?verb"]
            else:
                frame_verb = verb
            try:
                frame = json.loads(answer["?payload"])
            except json.JSONDecodeError:
                continue
            if not isinstance(frame, Mapping):
                continue
            key = (
                frame_verb,
                answer["?complement"],
                "" if answer["?preposition"] == "__none__" else answer["?preposition"],
                "" if answer["?property"] == "__none__" else answer["?property"],
            )
            records.append((key, answer["?predicate"], frame))
        return tuple(sorted(records, key=lambda item: (item[0], item[1])))

    def _refresh_knowledge_caches(self) -> None:
        """Invalidate parsed grammar and lexicon entries after knowledge changes."""
        engine = self.knowledge
        revision = engine.revision
        if engine is not self._cache_engine or revision != self._cache_revision:
            self._production_cache.clear()
            self._lexical_cache.clear()
            self._cache_engine = engine
            self._cache_revision = revision

    def _productions_for_symbol(
        self,
        symbol: str,
        *,
        continuation_only: bool = False,
    ) -> tuple[Production, ...]:
        """Load productions from the shared KB, filtering by generation role."""
        self._refresh_knowledge_caches()
        cache_key = (symbol, continuation_only)
        cached = self._production_cache.get(cache_key)
        if cached is not None:
            return cached
        records = self.knowledge.query_atom(
            Atom("grammar_production", (symbol, "?name", "?payload", "?continuation"))
        )
        productions = []
        for record in records:
            if continuation_only and record["?continuation"] != "true":
                continue
            try:
                payload = json.loads(record["?payload"])
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, Mapping):
                continue
            right = payload.get("right")
            meaning = payload.get("meaning")
            constraints = payload.get("constraints", ())
            if (
                not isinstance(right, list)
                or not isinstance(meaning, Mapping)
                or not isinstance(constraints, list)
                or any(not isinstance(item, Mapping) for item in constraints)
            ):
                continue
            productions.append(
                Production(
                    record["?name"],
                    symbol,
                    tuple(right),
                    meaning,
                    tuple(constraints),
                    record["?continuation"] == "true",
                )
            )
        result = tuple(productions)
        self._production_cache[cache_key] = result
        return result

    def _lexical_entries_for(
        self,
        category: str,
        word: str | None = None,
        *,
        continuation_only: bool = False,
    ) -> tuple[LexicalEntry, ...]:
        """Load lexical candidates from the shared KB, optionally by surface word."""
        self._refresh_knowledge_caches()
        cache_key = (category, word, continuation_only)
        cached = self._lexical_cache.get(cache_key)
        if cached is not None:
            return cached
        pattern = (
            (word, category, "?payload", "?continuation")
            if word is not None
            else ("?word", category, "?payload", "?continuation")
        )
        records = self.knowledge.query_atom(Atom("lexical_entry", pattern))
        entries = []
        for record in records:
            if continuation_only and record["?continuation"] != "true":
                continue
            try:
                meaning = json.loads(record["?payload"])
            except json.JSONDecodeError:
                continue
            if isinstance(meaning, Mapping):
                entries.append(
                    LexicalEntry(
                        record["?word"] if word is None else word,
                        category,
                        meaning,
                        record["?continuation"] == "true",
                    )
                )
        result = tuple(sorted(
            entries,
            key=lambda entry: (entry.word, json.dumps(entry.meaning, ensure_ascii=False, sort_keys=True)),
        ))
        self._lexical_cache[cache_key] = result
        return result

    def _has_world_fact(self, predicate: str, subject: str, object_value: str) -> bool:
        """Check positive world evidence through the shared inference mechanism."""
        return bool(
            self.knowledge.query_atom(
                Atom(predicate, (subject, object_value))
            )
        )

    def _has_negative_world_fact(
        self,
        predicate: str,
        subject: str,
        object_value: str,
    ) -> bool:
        """Check explicit negative evidence stored alongside ordinary facts."""
        return bool(
            self.knowledge.query_atom(
                Atom("world_negative", (predicate, subject, object_value))
            )
        )

    def _fact_for_meaning(
        self,
        meaning: Mapping[str, Any],
    ) -> tuple[str, str, str, str] | None:
        """Match a clause complement against declarative verb-frame templates."""
        subject_meaning = meaning.get("subject")
        verb_phrase = meaning.get("verb_phrase")
        if not isinstance(subject_meaning, Mapping) or not isinstance(verb_phrase, Mapping):
            return None
        if verb_phrase.get("kind") != "verb_phrase":
            return None

        complement = verb_phrase.get("complement")
        if not isinstance(complement, Mapping):
            return None

        verb = verb_phrase.get("lemma")
        tense = verb_phrase.get("tense")
        subject = subject_meaning.get("value")
        if not all(
            isinstance(value, str) and value
            for value in (verb, tense, subject)
        ):
            return None

        for frame_key, predicate, frame in self._verb_frame_records(verb):
            slots: dict[str, Any] = {}
            if not self._match_template(
                frame.get("answer_template"),
                complement,
                slots,
            ):
                continue
            object_meaning = slots.get("object")
            object_value = (
                object_meaning.get("value")
                if isinstance(object_meaning, Mapping)
                else object_meaning
            )
            if isinstance(object_value, str) and object_value:
                return predicate, subject, object_value, tense

        return None

    @classmethod
    def _match_template(
        cls,
        template: Any,
        value: Any,
        slots: dict[str, Any],
    ) -> bool:
        """Unify a declarative frame template with a semantic complement."""
        if isinstance(template, Mapping):
            if set(template) == {"slot"}:
                slot = template.get("slot")
                if not isinstance(slot, str) or not slot:
                    return False
                if slot in slots:
                    return slots[slot] == value
                slots[slot] = value
                return True
            if set(template) == {"default"}:
                return True
            if not isinstance(value, Mapping):
                return False
            return all(
                key in value and cls._match_template(template[key], value[key], slots)
                for key in template
            )

        if isinstance(template, list):
            return (
                isinstance(value, list)
                and len(template) == len(value)
                and all(
                    cls._match_template(template[index], value[index], slots)
                    for index in range(len(template))
                )
            )

        return template == value

    def _derivation_for_meaning(
        self,
        meaning: Mapping[str, Any],
    ) -> LanguageDerivation | None:
        """Resolve a composed clause only when a positive world fact supports it."""
        fact = self._fact_for_meaning(meaning)
        if fact is None:
            return None
        predicate, subject, object_value, tense = fact
        verb_phrase = meaning.get("verb_phrase")
        if isinstance(verb_phrase, Mapping) and verb_phrase.get("polarity") == "negative":
            if not self._has_negative_world_fact(predicate, subject, object_value):
                return None
        elif not self._has_world_fact(predicate, subject, object_value):
            return None
        return LanguageDerivation(predicate, subject, object_value, tense)

    def _parse_full(
        self,
        tokens: tuple[str, ...],
        *,
        continuation_only: bool = False,
    ) -> tuple[ParseNode, ...]:
        active: set[tuple[str, int]] = set()
        production_cache: dict[str, tuple[Production, ...]] = {}
        lexical_cache: dict[tuple[str, str], tuple[LexicalEntry, ...]] = {}

        def productions_for(symbol: str) -> tuple[Production, ...]:
            if symbol not in production_cache:
                production_cache[symbol] = self._productions_for_symbol(
                    symbol,
                    continuation_only=continuation_only,
                )
            return production_cache[symbol]

        def lexical_for(symbol: str, word: str) -> tuple[LexicalEntry, ...]:
            key = (symbol, word)
            if key not in lexical_cache:
                lexical_cache[key] = self._lexical_entries_for(
                    symbol,
                    word.casefold(),
                    continuation_only=continuation_only,
                )
            return lexical_cache[key]

        def parse_symbol(symbol: str, position: int) -> tuple[tuple[int, ParseNode | LexicalEntry], ...]:
            productions = productions_for(symbol)
            if not productions:
                if position >= len(tokens):
                    return ()

                lexical_entries = tuple(
                    (position + 1, entry)
                    for entry in lexical_for(symbol, tokens[position])
                )
                capture = self._capture_rules.get(symbol)
                if not isinstance(capture, Mapping):
                    return lexical_entries

                stop_before = capture.get("stop_before", ())
                stop_before_if_final = capture.get("stop_before_if_final", [])
                if (
                    not isinstance(stop_before, list)
                    or not all(isinstance(value, str) for value in stop_before)
                    or not isinstance(stop_before_if_final, list)
                    or not all(isinstance(value, str) for value in stop_before_if_final)
                ):
                    raise ValueError(f"Invalid capture boundaries for {symbol}.")

                end_position = position
                while end_position < len(tokens):
                    token = tokens[end_position].casefold()
                    if token in stop_before or (
                        token in stop_before_if_final
                        and end_position == len(tokens) - 1
                    ):
                        break
                    end_position += 1

                if end_position == position:
                    return lexical_entries

                field = capture.get("field", "value")
                if not isinstance(field, str) or not field:
                    raise ValueError(f"Invalid capture field for {symbol}.")

                separator = capture.get("separator")
                captured_tokens = tokens[position:end_position]
                value = (
                    separator.join(captured_tokens)
                    if isinstance(separator, str)
                    else render(Token(token) for token in captured_tokens)
                )
                captured = LexicalEntry(
                    value,
                    symbol,
                    {field: value},
                    continuation=False,
                )
                return (*lexical_entries, (end_position, captured))

            key = (symbol, position)
            if key in active:
                return ()
            active.add(key)
            results: list[tuple[int, ParseNode]] = []

            try:
                for production in productions:
                    states: list[tuple[int, tuple[ParseNode | LexicalEntry, ...]]] = [
                        (position, ())
                    ]
                    for child_symbol in production.right:
                        next_states: list[
                            tuple[int, tuple[ParseNode | LexicalEntry, ...]]
                        ] = []
                        for current_position, children in states:
                            for end_position, child in parse_symbol(child_symbol, current_position):
                                next_states.append((end_position, (*children, child)))
                        states = next_states
                        if not states:
                            break

                    results.extend(
                        (
                            end_position,
                            ParseNode(symbol, production, children),
                        )
                        for end_position, children in states
                        if self._satisfies_constraints(production, children)
                    )
            finally:
                active.remove(key)

            return tuple(results)

        return tuple(
            node
            for end_position, node in parse_symbol(self._start_symbol, 0)
            if end_position == len(tokens) and isinstance(node, ParseNode)
        )

    def _satisfies_constraints(
        self,
        production: Production,
        children: tuple[ParseNode | LexicalEntry, ...],
    ) -> bool:
        for constraint in production.constraints:
            kind = self._require_string(constraint, "kind")
            if kind != "feature_match":
                raise ValueError(f"Unsupported production constraint: {kind}")

            left_index = constraint.get("left_child")
            right_index = constraint.get("right_child")
            if (
                isinstance(left_index, bool)
                or not isinstance(left_index, int)
                or not 0 <= left_index < len(children)
                or isinstance(right_index, bool)
                or not isinstance(right_index, int)
                or not 0 <= right_index < len(children)
            ):
                raise ValueError("A production constraint references an invalid child.")

            left_field = self._require_string(constraint, "left_field")
            right_field = self._require_string(constraint, "right_field")
            left_meaning = self._evaluate(children[left_index])
            right_meaning = self._evaluate(children[right_index])
            if not isinstance(left_meaning, dict) or not isinstance(right_meaning, dict):
                return False

            left_value = left_meaning.get(left_field)
            right_value = right_meaning.get(right_field)
            if not isinstance(left_value, str) or not isinstance(right_value, str):
                return False
            if left_value != "*" and right_value != "*" and left_value != right_value:
                return False

        return True

    def _evaluate(self, node: ParseNode | LexicalEntry) -> Any:
        if isinstance(node, LexicalEntry):
            return dict(node.meaning)

        children = tuple(self._evaluate(child) for child in node.children)
        return self._evaluate_template(node.production.meaning, children)

    @classmethod
    def _evaluate_template(cls, template: Any, children: tuple[Any, ...]) -> Any:
        if isinstance(template, dict):
            if "child" in template:
                index = template["child"]
                if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(children):
                    raise ValueError("A semantic child reference is outside the production.")
                value = children[index]
                field = template.get("field")
                if field is None:
                    return value
                if not isinstance(value, dict) or field not in value:
                    raise ValueError(f"Semantic field is not available: {field}")
                return value[field]

            return {
                key: cls._evaluate_template(value, children)
                for key, value in template.items()
            }

        if isinstance(template, list):
            return [cls._evaluate_template(value, children) for value in template]

        return template

    @classmethod
    def _normalize(cls, text: str) -> tuple[str, ...]:
        return tuple(token.value.casefold() for token in tokenize_text(text))

    @staticmethod
    def _require_string(mapping: Mapping[str, Any], key: str) -> str:
        value = mapping.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Knowledge field '{key}' must be a non-empty string.")
        return value.strip()

    @staticmethod
    def _require_string_value(value: Any, label: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a non-empty string.")
        return value.strip()

    @staticmethod
    def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise ValueError(f"{label} must be an object.")
        return value
