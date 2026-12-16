"""Active language learning without token-to-entity pointing."""

from __future__ import annotations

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


class UnpointedSequenceDialogue:
    """Record unpointed teaching, questions, and corrections in one token stream."""

    def __init__(self) -> None:
        self.stream = TokenStream()
        self.learner = UnpointedLanguageLearner()

    def teach(
        self,
        utterance: str,
        before: Scene,
        after: Scene,
    ) -> UnpointedQuestion | None:
        """Submit an utterance and visible world change without referent labels."""
        if self.learner.construction is not None:
            raise RuntimeError("The learner already has a construction.")
        if self.learner.awaiting_answer:
            raise RuntimeError("Answer the pending question before adding another example.")

        observation = UnpointedObservation.create(utterance, before, after)
        self._append_observation(observation)
        question = self.learner.observe(observation)

        if question is not None:
            self._say(question.text)
        elif self.learner.has_example:
            self._say(
                "I have one example. Give me another description of the same kind "
                "of change, with different words for the entities."
            )
        else:
            self._say(
                "I could not find a stable comparison. Give me another pair of "
                "descriptions with the same kind of visible change."
            )
        return question

    def answer(
        self,
        affirmative: bool,
    ) -> tuple[UnpointedQuestion | None, UnpointedConstruction | None]:
        """Record a yes/no correction and update the current hypothesis."""
        if not isinstance(affirmative, bool):
            raise TypeError("The answer must be True or False.")
        if not self.learner.awaiting_answer:
            raise RuntimeError("There is no pending question to answer.")

        self.stream.append_turn("user", "yes" if affirmative else "no")
        question, construction = self.learner.answer(affirmative)

        if question is not None:
            self._say(question.text)
        elif construction is not None:
            changed_position = construction.participant_positions[
                construction.changed_participant
            ]
            self._say(
                f'I learned that "{construction.change_word}" describes a change '
                f'involving the entity named at word position {changed_position}.'
            )
        else:
            self._say(
                "I could not confirm a participant and change word from those "
                "examples. Give me another contrast to learn from."
            )
        return question, construction

    def interpret(
        self,
        utterance: str,
        before: Scene,
        after: Scene,
    ) -> UnpointedInterpretation | None:
        """Apply the learned construction to a new scene without pointing."""
        if self.learner.construction is None:
            raise RuntimeError("The learner has not acquired a construction.")
        if self.learner.awaiting_answer:
            raise RuntimeError("Answer the pending question before testing the construction.")

        observation = UnpointedObservation.create(utterance, before, after)
        self._append_observation(observation)
        interpretation = self.learner.interpret(observation)

        if interpretation is None:
            self._say(
                "I cannot confirm the learned pattern from this sentence "
                "and the observed change."
            )
            return None

        self._say(
            f'The observed change matches "{interpretation.change_word}". '
            f'The entity named at word position {interpretation.changed_token_index} '
            f'changed: {", ".join(interpretation.changed_properties)}.'
        )
        return interpretation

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
