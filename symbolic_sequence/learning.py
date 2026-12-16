"""Active acquisition of a word-to-observed-change construction."""

from __future__ import annotations

from dataclasses import dataclass

from .world import Observation


@dataclass(frozen=True, slots=True)
class Question:
    token_index: int
    word: str
    text: str


@dataclass(frozen=True, slots=True)
class Construction:
    pattern: tuple[str | None, ...]
    participant_positions: tuple[int, ...]
    change_word_index: int
    change_word: str
    changed_participant: int
    changed_properties: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Interpretation:
    change_word: str
    participants: tuple[str, ...]
    changed_participant: int
    changed_properties: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Draft:
    pattern: tuple[str | None, ...]
    participant_positions: tuple[int, ...]
    changed_participant: int
    changed_properties: tuple[str, ...]
    candidates: tuple[tuple[int, str], ...]


class ActiveLanguageLearner:
    """Choose word hypotheses from contrasts and ask the speaker to confirm them.

    No grammatical categories, event names, or semantic role labels are used.
    Entity-word locations come from pointing; the learner computes scene deltas
    and proposes every stable, ungrounded alphabetic token as a candidate.
    """

    def __init__(self) -> None:
        self.construction: Construction | None = None
        self._first: Observation | None = None
        self._second: Observation | None = None
        self._draft: _Draft | None = None
        self._candidate_index = 0
        self._pending_question: Question | None = None

    @property
    def awaiting_answer(self) -> bool:
        return self._pending_question is not None

    @property
    def has_example(self) -> bool:
        return self._first is not None

    @property
    def pending_question(self) -> Question | None:
        return self._pending_question

    def observe(self, observation: Observation) -> Question | None:
        """Add a grounded example and produce a candidate question when possible."""
        if self.construction is not None:
            raise RuntimeError("This learner has already acquired a construction.")
        if self.awaiting_answer:
            raise RuntimeError("Answer the pending question before adding another example.")

        if self._first is None:
            self._first = observation
            return None

        draft = self._compare(self._first, observation)
        if draft is None or not draft.candidates:
            self._first = observation
            self._second = None
            self._draft = None
            return None

        self._second = observation
        self._draft = draft
        self._candidate_index = 0
        return self._next_question()

    def answer(self, affirmative: bool) -> tuple[Question | None, Construction | None]:
        """Accept or reject the current word hypothesis and advance the dialogue."""
        if not isinstance(affirmative, bool):
            raise TypeError("The answer must be True or False.")
        if self._pending_question is None or self._draft is None or self._second is None:
            raise RuntimeError("There is no pending word hypothesis to answer.")

        question = self._pending_question
        self._pending_question = None

        if affirmative:
            self.construction = Construction(
                pattern=self._draft.pattern,
                participant_positions=self._draft.participant_positions,
                change_word_index=question.token_index,
                change_word=question.word,
                changed_participant=self._draft.changed_participant,
                changed_properties=self._draft.changed_properties,
            )
            self._clear_draft()
            return None, self.construction

        self._candidate_index += 1
        next_question = self._next_question()
        if next_question is None:
            self._first = self._second
            self._clear_draft()
        return next_question, None

    def interpret(self, observation: Observation) -> Interpretation | None:
        """Apply the learned construction and verify it against a fresh scene delta."""
        construction = self.construction
        if construction is None:
            return None

        tokens = observation.tokens()
        if len(tokens) != len(construction.pattern):
            return None

        referents = observation.referent_map()
        if tuple(sorted(referents)) != construction.participant_positions:
            return None

        for index, expected in enumerate(construction.pattern):
            if expected is not None and tokens[index] != expected:
                return None

        try:
            changes = observation.before.changes(observation.after)
        except ValueError:
            return None
        if len(changes) != 1:
            return None

        participants = tuple(referents[index] for index in construction.participant_positions)
        changed_entity = participants[construction.changed_participant]
        if set(changes) != {changed_entity}:
            return None
        changed_properties = changes[changed_entity]
        if changed_properties != construction.changed_properties:
            return None

        return Interpretation(
            construction.change_word,
            participants,
            construction.changed_participant,
            changed_properties,
        )

    def _next_question(self) -> Question | None:
        if self._draft is None:
            return None
        if self._candidate_index >= len(self._draft.candidates):
            return None

        index, word = self._draft.candidates[self._candidate_index]
        question = Question(
            index,
            word,
            f'Does the word "{word}" describe the change between the two scenes?',
        )
        self._pending_question = question
        return question

    def _clear_draft(self) -> None:
        self._second = None
        self._draft = None
        self._candidate_index = 0

    @classmethod
    def _compare(cls, first: Observation, second: Observation) -> _Draft | None:
        first_tokens = first.tokens()
        second_tokens = second.tokens()
        if len(first_tokens) != len(second_tokens):
            return None

        first_referents = first.referent_map()
        second_referents = second.referent_map()
        participant_positions = tuple(sorted(first_referents))
        if participant_positions != tuple(sorted(second_referents)):
            return None
        if not participant_positions:
            return None

        first_changes = cls._scene_changes(first)
        second_changes = cls._scene_changes(second)
        if first_changes is None or second_changes is None:
            return None

        first_changed_entity, first_properties = first_changes
        second_changed_entity, second_properties = second_changes
        first_changed_positions = [
            index for index, entity_id in first_referents.items()
            if entity_id == first_changed_entity
        ]
        second_changed_positions = [
            index for index, entity_id in second_referents.items()
            if entity_id == second_changed_entity
        ]
        if len(first_changed_positions) != 1 or first_changed_positions != second_changed_positions:
            return None
        if first_properties != second_properties:
            return None

        pattern: list[str | None] = []
        candidates: list[tuple[int, str]] = []
        for index, (first_token, second_token) in enumerate(zip(first_tokens, second_tokens)):
            if index in first_referents:
                if first_token == second_token:
                    return None
                if first_referents[index] == second_referents[index]:
                    return None
                pattern.append(None)
                continue

            if first_token != second_token:
                return None
            pattern.append(first_token)
            if first_token.isalpha():
                candidates.append((index, first_token))

        if not candidates:
            return None

        changed_participant = participant_positions.index(first_changed_positions[0])
        return _Draft(
            tuple(pattern),
            participant_positions,
            changed_participant,
            first_properties,
            tuple(candidates),
        )

    @staticmethod
    def _scene_changes(
        observation: Observation,
    ) -> tuple[str, tuple[str, ...]] | None:
        try:
            changes = observation.before.changes(observation.after)
        except ValueError:
            return None
        if len(changes) != 1:
            return None
        entity_id, properties = next(iter(changes.items()))
        return entity_id, properties
