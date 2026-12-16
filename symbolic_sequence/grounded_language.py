"""Acquire a reusable lexical change phrase from ordinary grounded examples.

This deliberately small learner is a bridge experiment, not an English parser.
It uses only whole utterances and scene observations. Entity names are grounded
by exact lexical occurrence of scene entity IDs; the speaker confirms a phrase
hypothesis, never a token index or grammatical role.
"""

from __future__ import annotations

from dataclasses import dataclass

from .tokens import tokenize
from .world import Scene


@dataclass(frozen=True, slots=True)
class GroundedExample:
    utterance: str
    before: Scene
    after: Scene


@dataclass(frozen=True, slots=True)
class PhraseHypothesis:
    phrase: str
    changed_properties: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GroundedInterpretation:
    utterance: str
    phrase: str
    entity: str
    changed_properties: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GroundingQuestion:
    text: str
    hypothesis: PhraseHypothesis


class GroundedPhraseLearner:
    """Learn a phrase-to-observed-change association from contrastive examples.

    The learner does not contain English grammar or a list of intents. It
    compares two ordinary utterances, excludes entity names grounded in their
    corresponding scenes, and proposes shared lexical spans as hypotheses.
    A speaker confirms or rejects each complete phrase hypothesis.
    """

    def __init__(self) -> None:
        self.examples: list[GroundedExample] = []
        self.knowledge: list[PhraseHypothesis] = []
        self._first: GroundedExample | None = None
        self._second: GroundedExample | None = None
        self._candidates: tuple[PhraseHypothesis, ...] = ()
        self._candidate_index = 0
        self._pending: GroundingQuestion | None = None

    @property
    def awaiting_answer(self) -> bool:
        return self._pending is not None

    @property
    def pending_question(self) -> GroundingQuestion | None:
        return self._pending

    def observe(
        self,
        utterance: str,
        before: Scene,
        after: Scene,
    ) -> GroundingQuestion | None:
        if self.awaiting_answer:
            raise RuntimeError("Answer the pending question before adding another example.")
        example = GroundedExample(utterance, before, after)
        self._validate(example)
        self.examples.append(example)

        if self._first is None:
            self._first = example
            return None

        first_change = self._single_change(self._first)
        second_change = self._single_change(example)
        if (
            first_change is None
            or second_change is None
            or first_change[1] != second_change[1]
        ):
            self._first = example
            return None

        first_entities = self._mentioned_entities(self._first)
        second_entities = self._mentioned_entities(example)
        if first_entities is None or second_entities is None:
            self._first = example
            return None

        first_words = self._words(self._first.utterance)
        second_words = self._words(example.utterance)
        first_entity_words = set(first_entities)
        second_entity_words = set(second_entities)
        first_shared = {
            word for word in first_words
            if word in second_words and word not in first_entity_words
        }
        second_shared = {
            word for word in second_words
            if word in first_shared and word not in second_entity_words
        }
        if not second_shared:
            self._first = example
            return None

        properties = first_change[1]
        candidates = tuple(
            PhraseHypothesis(word, properties)
            for word in dict.fromkeys(first_words)
            if word in second_shared
        )
        candidates = tuple(
            candidate for candidate in candidates
            if candidate not in self.knowledge
        )
        self._second = example
        self._candidates = candidates
        self._candidate_index = 0
        if not candidates:
            self._first = example
            self._clear_attempt()
            return None
        return self._question()

    def answer(self, accepted: bool) -> GroundingQuestion | PhraseHypothesis | None:
        if not isinstance(accepted, bool):
            raise TypeError("The answer must be True or False.")
        if not self.awaiting_answer:
            raise RuntimeError("There is no pending phrase hypothesis.")

        hypothesis = self._pending.hypothesis
        self._pending = None
        if accepted:
            if hypothesis not in self.knowledge:
                self.knowledge.append(hypothesis)
            self._clear_attempt()
            return hypothesis

        self._candidate_index += 1
        if self._candidate_index < len(self._candidates):
            return self._question()

        self._first = self._second
        self._clear_attempt()
        return None

    def interpret(
        self,
        utterance: str,
        before: Scene,
        after: Scene,
    ) -> GroundedInterpretation | None:
        example = GroundedExample(utterance, before, after)
        self._validate(example)
        change = self._single_change(example)
        entities = self._mentioned_entities(example)
        if change is None or entities is None:
            return None

        changed_entity, properties = change
        if changed_entity.casefold() not in entities:
            return None

        words = self._words(utterance)
        matches = [
            item for item in self.knowledge
            if item.changed_properties == properties and item.phrase in words
        ]
        if len(matches) != 1:
            return None

        return GroundedInterpretation(
            utterance,
            matches[0].phrase,
            changed_entity,
            properties,
        )

    def _question(self) -> GroundingQuestion:
        hypothesis = self._candidates[self._candidate_index]
        question = GroundingQuestion(
            f'Does "{hypothesis.phrase}" express the observed '
            f'{", ".join(hypothesis.changed_properties)} change?',
            hypothesis,
        )
        self._pending = question
        return question

    def _clear_attempt(self) -> None:
        self._second = None
        self._candidates = ()
        self._candidate_index = 0
        self._pending = None

    @classmethod
    def _validate(cls, example: GroundedExample) -> None:
        if not cls._words(example.utterance):
            raise ValueError("An utterance must contain words.")
        if example.before.entity_map().keys() != example.after.entity_map().keys():
            raise ValueError("Before and after scenes must contain the same entities.")

    @staticmethod
    def _single_change(
        example: GroundedExample,
    ) -> tuple[str, tuple[str, ...]] | None:
        try:
            changes = example.before.changes(example.after)
        except ValueError:
            return None
        if len(changes) != 1:
            return None
        return next(iter(changes.items()))

    @classmethod
    def _mentioned_entities(cls, example: GroundedExample) -> set[str] | None:
        words = set(cls._words(example.utterance))
        mentioned = {
            entity.entity_id.casefold()
            for entity in example.before.entities
            if entity.entity_id.casefold() in words
        }
        change = cls._single_change(example)
        if change is None or change[0].casefold() not in mentioned:
            return None
        return mentioned

    @staticmethod
    def _words(utterance: str) -> tuple[str, ...]:
        return tuple(
            token.value.strip(".,!?;:()[]{}\"'").casefold()
            for token in tokenize(utterance)
            if token.value.strip(".,!?;:()[]{}\"'").isalpha()
        )
