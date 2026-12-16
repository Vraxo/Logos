"""Acquire explicit lexical relation facts and reuse them for graph lookup."""

from __future__ import annotations

from dataclasses import dataclass

from .stream import TokenStream
from .tokens import tokenize


_EDGE_PUNCTUATION = ".,!?;:()[]{}\"'"


@dataclass(frozen=True, slots=True)
class RelationQuestion:
    kind: str
    text: str


@dataclass(frozen=True, slots=True)
class RelationFact:
    subject: str
    relation: str
    object: str


@dataclass(frozen=True, slots=True)
class RelationAnswer:
    status: str
    subject: str
    relation: str
    objects: tuple[str, ...]


class RelationalDialogueSession:
    """Store speaker-grounded triples and retrieve them from later utterances.

    No grammar, question type, or word position is inferred. The speaker
    explicitly selects each role from the current utterance. The session then
    performs generic directed-graph lookup over the confirmed lexical triples.
    """

    def __init__(self) -> None:
        self.stream = TokenStream()
        self.facts: list[RelationFact] = []
        self.history: list[str] = []
        self._current: str | None = None
        self._stage: str | None = None
        self._pending_question: RelationQuestion | None = None
        self._subject = ""
        self._relation = ""
        self._object = ""
        self._query_subject = ""
        self._query_relation = ""

    @property
    def awaiting_answer(self) -> bool:
        return self._pending_question is not None

    @property
    def pending_question(self) -> RelationQuestion | None:
        return self._pending_question

    def receive_fact(self, utterance: str) -> RelationQuestion:
        """Begin teaching one fact from an ordinary utterance."""
        self._ensure_idle()
        self._validate_utterance(utterance)
        self._current = utterance
        self.stream.append_turn("user", utterance)
        self._subject = ""
        self._relation = ""
        self._object = ""
        return self._ask(
            "fact-subject",
            "Which expression names the subject of the fact you want me to remember?",
        )

    def receive_query(self, utterance: str) -> RelationQuestion:
        """Begin a graph lookup using an ordinary, otherwise uninterpreted turn."""
        self._ensure_idle()
        self._validate_utterance(utterance)
        self._current = utterance
        self.stream.append_turn("user", utterance)
        self._query_subject = ""
        self._query_relation = ""
        return self._ask(
            "query-subject",
            "Which expression is the subject whose related value you are asking about?",
        )

    def answer(self, response: str | bool) -> RelationQuestion | RelationFact | RelationAnswer | None:
        """Answer one grounding question with yes/no or an exact phrase."""
        if not self.awaiting_answer:
            raise RuntimeError("There is no pending question to answer.")
        if isinstance(response, bool):
            display = "yes" if response else "no"
        elif isinstance(response, str) and response.strip():
            display = response.strip()
        else:
            raise TypeError("An answer must be a non-empty string or a boolean.")

        self.stream.append_turn("user", display)

        if self._stage == "fact-subject":
            self._subject = self._accept_phrase(display)
            if not self._subject:
                return self._repeat("fact-subject", "Choose an exact expression in the current utterance for the subject.")
            return self._ask("fact-relation", "Which expression states the relation connecting the subject to the object?")

        if self._stage == "fact-relation":
            self._relation = self._accept_phrase(display)
            if not self._relation:
                return self._repeat("fact-relation", "Choose an exact relation expression from the current utterance.")
            return self._ask("fact-object", "Which expression names the object of this relation?")

        if self._stage == "fact-object":
            self._object = self._accept_phrase(display)
            if not self._object:
                return self._repeat("fact-object", "Choose an exact expression in the current utterance for the object.")
            fact = RelationFact(self._subject, self._relation, self._object)
            return self._ask(
                "fact-confirm",
                f'Remember this directed fact: "{fact.subject}" — "{fact.relation}" → "{fact.object}"?',
            )

        if self._stage == "fact-confirm":
            decision = self._yes_no(display)
            if decision is None:
                return self._repeat("fact-confirm", "Please answer yes or no.")
            fact = RelationFact(self._subject, self._relation, self._object)
            if decision:
                key = self._fact_key(fact)
                if not any(self._fact_key(item) == key for item in self.facts):
                    self.facts.append(fact)
                self.history.append(self._current or "")
                self._say(f"Stored one relation fact: {fact.subject} — {fact.relation} → {fact.object}.")
                self._clear()
                return fact
            self._say("I did not store that fact.")
            self._clear()
            return None

        if self._stage == "query-subject":
            self._query_subject = self._accept_phrase(display)
            if not self._query_subject:
                return self._repeat("query-subject", "Choose an exact subject expression from the current utterance.")
            return self._ask("query-relation", "Which exact expression identifies the relation to look up?")

        if self._stage == "query-relation":
            self._query_relation = self._accept_phrase(display)
            if not self._query_relation:
                return self._repeat("query-relation", "Choose an exact relation expression from the current utterance.")
            matches = tuple(
                dict.fromkeys(
                    fact.object
                    for fact in self.facts
                    if self._phrase_key(fact.subject) == self._phrase_key(self._query_subject)
                    and self._phrase_key(fact.relation) == self._phrase_key(self._query_relation)
                )
            )
            status = "found" if len(matches) == 1 else "ambiguous" if matches else "unknown"
            result = RelationAnswer(status, self._query_subject, self._query_relation, matches)
            if status == "found":
                self._say(f"Known value: {matches[0]}.")
            elif status == "ambiguous":
                self._say("More than one value is stored: " + ", ".join(matches) + ".")
            else:
                self._say("I have no stored fact for that subject and relation.")
            self._clear()
            return result

        raise RuntimeError("The dialogue has no active question.")

    def _accept_phrase(self, display: str) -> str:
        phrase = self._phrase_key(display)
        if not phrase or not self._contains(self._current or "", phrase):
            return ""
        return " ".join(token.value.strip(_EDGE_PUNCTUATION) for token in tokenize(display))

    def _ask(self, kind: str, text: str) -> RelationQuestion:
        question = RelationQuestion(kind, text)
        self._stage = kind
        self._pending_question = question
        self.stream.append_turn("assistant", text)
        return question

    def _repeat(self, kind: str, text: str) -> RelationQuestion:
        return self._ask(kind, text)

    def _say(self, text: str) -> None:
        self.stream.append_turn("assistant", text)

    def _clear(self) -> None:
        self._current = None
        self._stage = None
        self._pending_question = None
        self._subject = self._relation = self._object = ""
        self._query_subject = self._query_relation = ""

    def _ensure_idle(self) -> None:
        if self.awaiting_answer:
            raise RuntimeError("Answer the pending question before starting another turn.")

    @staticmethod
    def _validate_utterance(utterance: str) -> None:
        if not isinstance(utterance, str) or not tokenize(utterance):
            raise ValueError("An utterance must contain text.")
        if any(token.value.startswith("<") and token.value.endswith(">") for token in tokenize(utterance)):
            raise ValueError("Utterances cannot contain protocol markers.")

    @classmethod
    def _contains(cls, utterance: str, phrase: tuple[str, ...]) -> bool:
        tokens = tuple(cls._normalize(token.value) for token in tokenize(utterance))
        return any(tokens[index:index + len(phrase)] == phrase for index in range(len(tokens) - len(phrase) + 1))

    @classmethod
    def _phrase_key(cls, phrase: str) -> tuple[str, ...]:
        return tuple(cls._normalize(token.value) for token in tokenize(phrase) if cls._normalize(token.value))

    @classmethod
    def _normalize(cls, token: str) -> str:
        return token.strip(_EDGE_PUNCTUATION).casefold()

    @classmethod
    def _fact_key(cls, fact: RelationFact) -> tuple[tuple[str, ...], ...]:
        return (
            cls._phrase_key(fact.subject),
            cls._phrase_key(fact.relation),
            cls._phrase_key(fact.object),
        )

    @staticmethod
    def _yes_no(value: str) -> bool | None:
        normalized = value.strip().casefold()
        if normalized in ("yes", "y"):
            return True
        if normalized in ("no", "n"):
            return False
        return None
