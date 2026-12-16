"""Acquire participant and change-word slots without token pointing."""

from __future__ import annotations

from dataclasses import dataclass

from .tokens import tokenize
from .world import Scene


@dataclass(frozen=True, slots=True)
class UnpointedObservation:
    utterance: str
    before: Scene
    after: Scene

    @classmethod
    def create(
        cls,
        utterance: str,
        before: Scene,
        after: Scene,
    ) -> "UnpointedObservation":
        tokens = tokenize(utterance)
        if not tokens:
            raise ValueError("An observation needs an utterance.")
        if any(
            token.value.startswith("<") and token.value.endswith(">")
            for token in tokens
        ):
            raise ValueError("Utterances cannot contain protocol markers.")
        if before.entity_map().keys() != after.entity_map().keys():
            raise ValueError("Before and after scenes must contain the same entities.")
        return cls(utterance, before, after)

    def tokens(self) -> tuple[str, ...]:
        return tuple(token.value.casefold() for token in tokenize(self.utterance))


@dataclass(frozen=True, slots=True)
class UnpointedQuestion:
    kind: str
    token_index: int
    word: str
    text: str


@dataclass(frozen=True, slots=True)
class UnpointedConstruction:
    pattern: tuple[str | None, ...]
    participant_positions: tuple[int, ...]
    changed_participant: int
    change_word_index: int
    change_word: str
    changed_properties: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class UnpointedInterpretation:
    change_word: str
    changed_token_index: int
    changed_entity_id: str
    changed_properties: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Draft:
    pattern: tuple[str | None, ...]
    participant_positions: tuple[int, ...]
    changed_properties: tuple[str, ...]
    referent_candidates: tuple[tuple[int, str, str], ...]
    change_candidates: tuple[tuple[int, str], ...]


class UnpointedLanguageLearner:
    """Infer a participant slot and change word through yes/no dialogue.

    The learner receives ordinary utterances and observable scenes only.
    It receives no token-to-entity position map. It proposes varying token
    positions as candidate entity words, confirms each candidate in both
    examples, and then asks which stable word describes the observed change.
    """

    def __init__(self) -> None:
        self.construction: UnpointedConstruction | None = None
        self._first: UnpointedObservation | None = None
        self._second: UnpointedObservation | None = None
        self._draft: _Draft | None = None
        self._stage: str | None = None
        self._candidate_index = 0
        self._pending_question: UnpointedQuestion | None = None
        self._changed_participant: int | None = None

    @property
    def awaiting_answer(self) -> bool:
        return self._pending_question is not None

    @property
    def has_example(self) -> bool:
        return self._first is not None

    @property
    def pending_question(self) -> UnpointedQuestion | None:
        return self._pending_question

    def observe(
        self,
        observation: UnpointedObservation,
    ) -> UnpointedQuestion | None:
        """Add one unpointed example and propose a hypothesis when possible."""
        if self.construction is not None:
            raise RuntimeError("This learner has already acquired a construction.")
        if self.awaiting_answer:
            raise RuntimeError("Answer the pending question before adding another example.")

        if self._first is None:
            self._first = observation
            return None

        draft = self._compare(self._first, observation)
        if draft is None:
            self._first = observation
            self._clear_attempt()
            return None

        self._second = observation
        self._draft = draft
        self._stage = "participant-first"
        self._candidate_index = 0
        return self._next_question()

    def answer(
        self,
        affirmative: bool,
    ) -> tuple[UnpointedQuestion | None, UnpointedConstruction | None]:
        """Accept or reject one participant/change-word hypothesis."""
        if not isinstance(affirmative, bool):
            raise TypeError("The answer must be True or False.")
        if self._pending_question is None or self._draft is None or self._second is None:
            raise RuntimeError("There is no pending hypothesis to answer.")

        question = self._pending_question
        self._pending_question = None

        if self._stage == "participant-first":
            if affirmative:
                self._stage = "participant-second"
                return self._next_question(), None

            self._candidate_index += 1
            next_question = self._next_question()
            if next_question is None:
                self._reset_to_second_example()
            return next_question, None

        if self._stage == "participant-second":
            if affirmative:
                self._changed_participant = self._draft.participant_positions.index(
                    question.token_index
                )
                self._stage = "change"
                self._candidate_index = 0
                next_question = self._next_question()
                if next_question is not None:
                    return next_question, None
                self._reset_to_second_example()
                return None, None

            self._candidate_index += 1
            self._stage = "participant-first"
            next_question = self._next_question()
            if next_question is None:
                self._reset_to_second_example()
            return next_question, None

        if self._stage == "change":
            if affirmative:
                if self._changed_participant is None:
                    raise RuntimeError("The changed participant has not been identified.")
                self.construction = UnpointedConstruction(
                    pattern=self._draft.pattern,
                    participant_positions=self._draft.participant_positions,
                    changed_participant=self._changed_participant,
                    change_word_index=question.token_index,
                    change_word=question.word,
                    changed_properties=self._draft.changed_properties,
                )
                construction = self.construction
                self._clear_attempt()
                return None, construction

            self._candidate_index += 1
            next_question = self._next_question()
            if next_question is None:
                self._reset_to_second_example()
            return next_question, None

        raise RuntimeError("The learner has no active hypothesis stage.")

    def interpret(
        self,
        observation: UnpointedObservation,
    ) -> UnpointedInterpretation | None:
        """Apply the learned slot pattern to a fresh scene without token pointing."""
        construction = self.construction
        if construction is None:
            return None

        tokens = observation.tokens()
        if len(tokens) != len(construction.pattern):
            return None

        for index, expected in enumerate(construction.pattern):
            if expected is not None and tokens[index] != expected:
                return None

        if len(observation.before.entities) != len(construction.participant_positions):
            return None

        try:
            changes = observation.before.changes(observation.after)
        except ValueError:
            return None
        if len(changes) != 1:
            return None

        changed_entity_id, changed_properties = next(iter(changes.items()))
        if changed_properties != construction.changed_properties:
            return None

        changed_token_index = construction.participant_positions[
            construction.changed_participant
        ]
        return UnpointedInterpretation(
            construction.change_word,
            changed_token_index,
            changed_entity_id,
            changed_properties,
        )

    def _next_question(self) -> UnpointedQuestion | None:
        if self._draft is None or self._stage is None:
            return None

        if self._stage == "participant-first":
            candidates = self._draft.referent_candidates
            if self._candidate_index >= len(candidates):
                return None
            index, first_word, _ = candidates[self._candidate_index]
            question = UnpointedQuestion(
                "participant-first",
                index,
                first_word,
                f'In the first example, does "{first_word}" name the entity whose properties changed?',
            )
        elif self._stage == "participant-second":
            candidates = self._draft.referent_candidates
            if self._candidate_index >= len(candidates):
                return None
            index, _, second_word = candidates[self._candidate_index]
            question = UnpointedQuestion(
                "participant-second",
                index,
                second_word,
                f'In the second example, does "{second_word}" name the entity whose properties changed?',
            )
        else:
            candidates = self._draft.change_candidates
            if self._candidate_index >= len(candidates):
                return None
            index, word = candidates[self._candidate_index]
            question = UnpointedQuestion(
                "change",
                index,
                word,
                f'Does "{word}" describe the change shared by the two scenes?',
            )

        self._pending_question = question
        return question

    def _reset_to_second_example(self) -> None:
        if self._second is not None:
            self._first = self._second
        self._clear_attempt()

    def _clear_attempt(self) -> None:
        self._second = None
        self._draft = None
        self._stage = None
        self._candidate_index = 0
        self._pending_question = None
        self._changed_participant = None

    @classmethod
    def _compare(
        cls,
        first: UnpointedObservation,
        second: UnpointedObservation,
    ) -> _Draft | None:
        first_tokens = first.tokens()
        second_tokens = second.tokens()
        if len(first_tokens) != len(second_tokens):
            return None

        participant_positions = tuple(
            index
            for index, (first_token, second_token) in enumerate(
                zip(first_tokens, second_tokens)
            )
            if first_token != second_token
        )
        if len(participant_positions) < 2:
            return None
        if any(
            not first_tokens[index].isalpha() or not second_tokens[index].isalpha()
            for index in participant_positions
        ):
            return None

        if len(first.before.entities) != len(participant_positions):
            return None
        if len(second.before.entities) != len(participant_positions):
            return None

        first_changes = cls._scene_changes(first)
        second_changes = cls._scene_changes(second)
        if first_changes is None or second_changes is None:
            return None

        _, first_properties = first_changes
        _, second_properties = second_changes
        if first_properties != second_properties:
            return None

        pattern: list[str | None] = []
        referent_candidates: list[tuple[int, str, str]] = []
        change_candidates: list[tuple[int, str]] = []
        for index, (first_token, second_token) in enumerate(zip(first_tokens, second_tokens)):
            if index in participant_positions:
                pattern.append(None)
                referent_candidates.append((index, first_token, second_token))
                continue

            pattern.append(first_token)
            if first_token.isalpha():
                change_candidates.append((index, first_token))

        if not referent_candidates or not change_candidates:
            return None

        return _Draft(
            tuple(pattern),
            participant_positions,
            first_properties,
            tuple(referent_candidates),
            tuple(change_candidates),
        )

    @staticmethod
    def _scene_changes(
        observation: UnpointedObservation,
    ) -> tuple[str, tuple[str, ...]] | None:
        try:
            changes = observation.before.changes(observation.after)
        except ValueError:
            return None
        if len(changes) != 1:
            return None
        return next(iter(changes.items()))
