"""Interactive learning dialogue backed by the unified token stream."""

from __future__ import annotations

from .learning import ActiveLanguageLearner, Construction, Interpretation, Question
from .stream import TokenStream
from .tokens import Token, tokenize
from .world import Observation, Scene


class SequenceDialogue:
    """Run active language learning while recording every event in one stream."""

    def __init__(self) -> None:
        self.stream = TokenStream()
        self.learner = ActiveLanguageLearner()

    def teach(
        self,
        utterance: str,
        before: Scene,
        after: Scene,
        referents: dict[int, str],
    ) -> Question | None:
        """Submit one utterance grounded in a before/after scene and pointing."""
        if self.learner.construction is not None:
            raise RuntimeError("The learner already has a construction.")
        if self.learner.awaiting_answer:
            raise RuntimeError("Answer the pending question before adding another example.")

        observation = Observation.create(utterance, before, after, referents)
        self._append_observation(observation)
        question = self.learner.observe(observation)

        if question is not None:
            self._say(question.text)
        elif self.learner.has_example:
            self._say(
                "I have one example. Give me another description of the same kind "
                "of change, using different entity words."
            )
        else:
            self._say(
                "Those examples did not give me a stable comparison. "
                "Try another pair with the same wording and different entity words."
            )
        return question

    def answer(self, affirmative: bool) -> tuple[Question | None, Construction | None]:
        """Record a yes/no correction and update the current word hypothesis."""
        if not isinstance(affirmative, bool):
            raise TypeError("The answer must be True or False.")
        if not self.learner.awaiting_answer:
            raise RuntimeError("There is no pending question to answer.")

        self.stream.append_turn("user", "yes" if affirmative else "no")
        question, construction = self.learner.answer(affirmative)

        if question is not None:
            self._say(question.text)
        elif construction is not None:
            position = construction.participant_positions[construction.changed_participant]
            properties = ", ".join(construction.changed_properties)
            self._say(
                f'I learned that "{construction.change_word}" describes a change '
                f'involving the entity named at word position {position}. '
                f'The observed changed properties were: {properties}.'
            )
        else:
            self._say(
                "None of those words matched the change. "
                "Give me another pair of examples to compare."
            )
        return question, construction

    def interpret(
        self,
        utterance: str,
        before: Scene,
        after: Scene,
        referents: dict[int, str],
    ) -> Interpretation | None:
        """Test the acquired construction on a new grounded utterance."""
        if self.learner.construction is None:
            raise RuntimeError("The learner has not acquired a construction.")
        if self.learner.awaiting_answer:
            raise RuntimeError("Answer the pending question before testing the construction.")

        observation = Observation.create(utterance, before, after, referents)
        self._append_observation(observation)
        interpretation = self.learner.interpret(observation)

        if interpretation is None:
            self._say(
                "I cannot confirm the learned pattern from this sentence "
                "and the observed change."
            )
            return None

        changed_position = self.learner.construction.participant_positions[
            interpretation.changed_participant
        ]
        properties = ", ".join(interpretation.changed_properties)
        self._say(
            f'The observed change matches "{interpretation.change_word}". '
            f'The entity at word position {changed_position} changed: {properties}.'
        )
        return interpretation

    def _append_observation(self, observation: Observation) -> None:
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
        pointing = tuple(
            Token(f"{index}:{entity_id}")
            for index, entity_id in observation.referents
        )
        self.stream.append_turn_tokens("pointing", (Token("<referents>"), *pointing))

    def _say(self, text: str) -> None:
        self.stream.append_turn_tokens("assistant", tokenize(text))
