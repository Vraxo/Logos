"""Retain multiple unpointed constructions and clarify ambiguous matches."""

from __future__ import annotations

from .composition import UnpointedComposition, match_compositions
from .stream import TokenStream
from .tokens import Token, tokenize
from .unpointed import (
    UnpointedConstruction,
    UnpointedInterpretation,
    UnpointedLanguageLearner,
    UnpointedObservation,
    UnpointedQuestion,
)
from .world import Scene


class UnpointedMultiSession:
    """Learn and use multiple constructions in one continuous conversation."""

    def __init__(self) -> None:
        self.stream = TokenStream()
        self.learner = UnpointedLanguageLearner()
        self.constructions: list[UnpointedConstruction] = []
        self._clarification_candidates: tuple[UnpointedInterpretation, ...] = ()
        self._clarification_tokens: tuple[str, ...] = ()
        self._clarification_index = 0
        self._pending_question: UnpointedQuestion | None = None
        self._composition_candidates: tuple[UnpointedComposition, ...] = ()
        self._composition_index = 0
        self._pending_composition_question: UnpointedQuestion | None = None

    @property
    def awaiting_answer(self) -> bool:
        return (
            self._pending_composition_question is not None
            or self._pending_question is not None
            or self.learner.awaiting_answer
        )

    @property
    def pending_question(self) -> UnpointedQuestion | None:
        return (
            self._pending_composition_question
            or self._pending_question
            or self.learner.pending_question
        )

    def teach(
        self,
        utterance: str,
        before: Scene,
        after: Scene,
    ) -> UnpointedQuestion | None:
        """Learn another construction without discarding earlier constructions."""
        if self.awaiting_answer:
            raise RuntimeError("Answer the pending question before adding another example.")

        observation = UnpointedObservation.create(utterance, before, after)
        self._append_observation(observation)
        question = self.learner.observe(observation)

        if question is not None:
            self._say(question.text)
        elif self.learner.has_example:
            self._say(
                "I have one example for the next construction. "
                "Give me another description of the same kind of change."
            )
        else:
            self._say(
                "I could not find a stable comparison. Give me another pair "
                "of descriptions with the same kind of visible change."
            )
        return question

    def answer(
        self,
        affirmative: bool,
    ) -> tuple[
        UnpointedQuestion | None,
        UnpointedConstruction | UnpointedInterpretation | UnpointedComposition | None,
    ]:
        """Answer a learning, interpretation, or composition question."""
        if not isinstance(affirmative, bool):
            raise TypeError("The answer must be True or False.")
        if not self.awaiting_answer:
            raise RuntimeError("There is no pending question to answer.")

        self.stream.append_turn("user", "yes" if affirmative else "no")

        if self._pending_composition_question is not None:
            return self._answer_composition(affirmative)

        if self._pending_question is not None:
            return self._answer_clarification(affirmative)

        question, construction = self.learner.answer(affirmative)
        if question is not None:
            self._say(question.text)
            return question, None

        if construction is None:
            self._say(
                "I could not confirm a participant and change word from those "
                "examples. Give me another contrast to learn from."
            )
            return None, None

        if construction not in self.constructions:
            self.constructions.append(construction)
        self.learner = UnpointedLanguageLearner()
        self._say(
            f'I learned another meaning for "{construction.change_word}". '
            f'The changing participant is at word position '
            f'{construction.participant_positions[construction.changed_participant]}. '
            f'I now retain {len(self.constructions)} construction(s).'
        )
        return None, construction

    def interpret(
        self,
        utterance: str,
        before: Scene,
        after: Scene,
    ) -> UnpointedQuestion | UnpointedInterpretation | None:
        """Use retained constructions, asking when more than one interpretation fits."""
        if self.awaiting_answer:
            raise RuntimeError("Answer the pending question before interpreting another turn.")

        observation = UnpointedObservation.create(utterance, before, after)
        self._append_observation(observation)

        try:
            changes = before.changes(after)
        except ValueError:
            changes = {}

        if len(changes) != 1:
            self._say("I cannot identify one changing entity in the observed scene.")
            return None

        changed_entity, changed_properties = next(iter(changes.items()))
        tokens = observation.tokens()
        display_tokens = tuple(token.value for token in tokenize(utterance))
        candidates: list[UnpointedInterpretation] = []

        for construction in self.constructions:
            if len(tokens) != len(construction.pattern):
                continue
            if len(before.entities) != len(construction.participant_positions):
                continue
            if changed_properties != construction.changed_properties:
                continue

            if any(
                expected is not None and tokens[index] != expected
                for index, expected in enumerate(construction.pattern)
            ):
                continue

            changed_token_index = construction.participant_positions[
                construction.changed_participant
            ]
            candidates.append(UnpointedInterpretation(
                construction.change_word,
                changed_token_index,
                changed_entity,
                changed_properties,
            ))

        if not candidates:
            self._say("I do not have a learned construction that matches this sentence and change.")
            return None

        if len(candidates) == 1:
            interpretation = candidates[0]
            self._say(self._interpretation_text(interpretation))
            return interpretation

        self._clarification_candidates = tuple(candidates)
        self._clarification_tokens = display_tokens
        self._clarification_index = 0
        question = self._next_clarification()
        self._say(question.text)
        return question

    def interpret_composition(
        self,
        utterance: str,
        before: Scene,
        after: Scene,
    ) -> UnpointedQuestion | UnpointedComposition | None:
        """Match multiple learned phrase spans to multiple observed scene changes."""
        if self.awaiting_answer:
            raise RuntimeError("Answer the pending question before interpreting another turn.")

        observation = UnpointedObservation.create(utterance, before, after)
        self._append_observation(observation)

        candidates = match_compositions(observation, self.constructions)
        if not candidates:
            self._say(
                "I could not assign every observed entity change to a distinct, "
                "non-overlapping learned phrase."
            )
            return None

        if len(candidates) == 1:
            composition = candidates[0]
            self._say(self._composition_text(composition))
            return composition

        self._composition_candidates = candidates
        self._composition_index = 0
        question = self._next_composition_question()
        self._say(question.text)
        return question

    def _answer_clarification(
        self,
        affirmative: bool,
    ) -> tuple[UnpointedQuestion | None, UnpointedInterpretation | None]:
        if affirmative:
            interpretation = self._clarification_candidates[
                self._clarification_index
            ]
            self._clear_clarification()
            self._say(self._interpretation_text(interpretation))
            return None, interpretation

        self._clarification_index += 1
        question = self._next_clarification()
        if question is not None:
            self._say(question.text)
            return question, None

        self._clear_clarification()
        self._say(
            "I could not distinguish the matching constructions from your answers. "
            "I will leave this interpretation unresolved."
        )
        return None, None

    def _answer_composition(
        self,
        affirmative: bool,
    ) -> tuple[UnpointedQuestion | None, UnpointedComposition | None]:
        if affirmative:
            composition = self._composition_candidates[self._composition_index]
            self._clear_composition()
            self._say(self._composition_text(composition))
            return None, composition

        self._composition_index += 1
        question = self._next_composition_question()
        if question is not None:
            self._say(question.text)
            return question, None

        self._clear_composition()
        self._say(
            "I could not distinguish the possible phrase-to-change assignments. "
            "I will leave this composition unresolved."
        )
        return None, None

    def _next_clarification(self) -> UnpointedQuestion | None:
        if self._clarification_index >= len(self._clarification_candidates):
            return None

        candidate = self._clarification_candidates[self._clarification_index]
        word = self._clarification_tokens[candidate.changed_token_index]
        question = UnpointedQuestion(
            "clarify",
            candidate.changed_token_index,
            word,
            f'Does the changing participant correspond to "{word}"?',
        )
        self._pending_question = question
        return question

    def _next_composition_question(self) -> UnpointedQuestion | None:
        if self._composition_index >= len(self._composition_candidates):
            return None

        composition = self._composition_candidates[self._composition_index]
        question = UnpointedQuestion(
            "composition",
            composition.interpretations[0].changed_token_index,
            composition.interpretations[0].change_word,
            f"Does this mapping fit the observed scene changes: "
            f"{self._composition_description(composition)}?",
        )
        self._pending_composition_question = question
        return question

    @staticmethod
    def _interpretation_text(interpretation: UnpointedInterpretation) -> str:
        return (
            f'The change described by "{interpretation.change_word}" involves '
            f'the entity associated with participant position '
            f'{interpretation.changed_token_index}: '
            f'{", ".join(interpretation.changed_properties)}.'
        )

    @classmethod
    def _composition_description(cls, composition: UnpointedComposition) -> str:
        return "; ".join(
            f'"{item.change_word}" at word {item.changed_token_index + 1} '
            f'-> entity "{item.changed_entity_id}" '
            f'({", ".join(item.changed_properties)})'
            for item in composition.interpretations
        )

    @classmethod
    def _composition_text(cls, composition: UnpointedComposition) -> str:
        return (
            f"I matched {len(composition.interpretations)} learned changes: "
            f"{cls._composition_description(composition)}."
        )

    def _clear_clarification(self) -> None:
        self._clarification_candidates = ()
        self._clarification_tokens = ()
        self._clarification_index = 0
        self._pending_question = None

    def _clear_composition(self) -> None:
        self._composition_candidates = ()
        self._composition_index = 0
        self._pending_composition_question = None

    def _append_observation(self, observation: UnpointedObservation) -> None:
        self.stream.append_turn("user", observation.utterance)
        self.stream.append_turn_tokens(
            "world",
            (
                Token("<before>"),
                Token(observation.before.to_json()),
                Token("<after>"),
                Token(observation.after.to_json()),
            ),
        )

    def _say(self, text: str) -> None:
        self.stream.append_turn_tokens("assistant", tokenize(text))
