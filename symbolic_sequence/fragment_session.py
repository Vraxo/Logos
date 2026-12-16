"""Learn lexical fragments that survive participant and context variation."""

from __future__ import annotations

from dataclasses import dataclass

from .stream import TokenStream
from .tokens import Token, tokenize
from .unpointed import UnpointedInterpretation, UnpointedObservation, UnpointedQuestion
from .world import Scene


_EDGE_PUNCTUATION = ".,!?;:()[]{}\"'"


@dataclass(frozen=True, slots=True)
class UnpointedFragment:
    """A confirmed lexical change word and its observed property signature."""

    change_word: str
    changed_properties: tuple[str, ...]


class UnpointedFragmentSession:
    """Learn a change-word fragment without retaining sentence shape or word slots.

    Acquisition uses two contrastive utterances and before/after scenes. Shared
    words are candidates for the change word; varying words are candidates for
    the changed entity mention. The speaker confirms the hypotheses. At use
    time, the change word may occur anywhere and the speaker re-grounds the
    changed entity from the current utterance's tokens.
    """

    def __init__(self) -> None:
        self.stream = TokenStream()
        self.fragments: list[UnpointedFragment] = []
        self._first: UnpointedObservation | None = None
        self._second: UnpointedObservation | None = None
        self._learning_properties: tuple[str, ...] = ()
        self._first_participants: tuple[tuple[int, str, str], ...] = ()
        self._second_participants: tuple[tuple[int, str, str], ...] = ()
        self._change_candidates: tuple[tuple[int, str, str], ...] = ()
        self._stage: str | None = None
        self._candidates: tuple[tuple[int, str, str], ...] = ()
        self._candidate_index = 0
        self._accepted: list[tuple[int, str, str]] = []
        self._pending_question: UnpointedQuestion | None = None
        self._active_fragment: UnpointedFragment | None = None
        self._changed_entity_id: str | None = None
        self._interpretation_properties: tuple[str, ...] = ()

    @property
    def awaiting_answer(self) -> bool:
        return self._pending_question is not None

    @property
    def pending_question(self) -> UnpointedQuestion | None:
        return self._pending_question

    def teach(
        self,
        utterance: str,
        before: Scene,
        after: Scene,
    ) -> UnpointedQuestion | None:
        """Add a contrastive example and ask for grounding when two fit."""
        if self.awaiting_answer:
            raise RuntimeError("Answer the pending question before adding another example.")

        observation = UnpointedObservation.create(utterance, before, after)
        self._append_observation(observation)

        if self._first is None:
            self._first = observation
            self._say(
                "I have one example. Give me another description of a similar "
                "change, using different entity words or surrounding words."
            )
            return None

        first_change = self._single_change(self._first)
        second_change = self._single_change(observation)
        if (
            first_change is None
            or second_change is None
            or first_change[1] != second_change[1]
        ):
            self._first = observation
            self._say(
                "These examples do not show one matching kind of property change. "
                "I will use the latest example as the start of a new comparison."
            )
            return None

        first_words = self._unique_words(self._word_tokens(self._first.utterance))
        second_words = self._unique_words(self._word_tokens(observation.utterance))
        second_set = {word for _, _, word in second_words}
        shared_words = {
            word
            for _, _, word in first_words
            if word in second_set
        }

        self._first_participants = tuple(
            item for item in first_words if item[2] not in shared_words
        )
        self._second_participants = tuple(
            item for item in second_words if item[2] not in shared_words
        )
        self._change_candidates = tuple(
            item for item in first_words if item[2] in shared_words
        )
        if (
            not self._first_participants
            or not self._second_participants
            or not self._change_candidates
        ):
            self._first = observation
            self._clear_learning()
            self._say(
                "I could not find both varying entity words and a shared word "
                "to test as the change fragment. Give me another contrast."
            )
            return None

        self._second = observation
        self._learning_properties = first_change[1]
        return self._ask("learning-first", self._first_participants)

    def answer(
        self,
        affirmative: bool,
    ) -> tuple[
        UnpointedQuestion | None,
        UnpointedFragment | UnpointedInterpretation | None,
    ]:
        """Accept or reject the current grounding hypothesis."""
        if not isinstance(affirmative, bool):
            raise TypeError("The answer must be True or False.")
        if not self.awaiting_answer:
            raise RuntimeError("There is no pending question to answer.")

        self.stream.append_turn("user", "yes" if affirmative else "no")
        if affirmative:
            self._accepted.append(self._candidates[self._candidate_index])
        self._candidate_index += 1

        if self._candidate_index < len(self._candidates):
            question = self._next_question()
            self._say(question.text)
            return question, None

        return self._finish_stage()

    def interpret(
        self,
        utterance: str,
        before: Scene,
        after: Scene,
    ) -> UnpointedQuestion | None:
        """Use a learned word fragment in a new order and arbitrary context."""
        if self.awaiting_answer:
            raise RuntimeError("Answer the pending question before interpreting another turn.")

        observation = UnpointedObservation.create(utterance, before, after)
        self._append_observation(observation)
        change = self._single_change(observation)
        if change is None:
            self._say("I cannot identify exactly one changing entity in this scene.")
            return None

        changed_entity_id, properties = change
        words = self._word_tokens(utterance)
        matching = [
            fragment
            for fragment in self.fragments
            if fragment.changed_properties == properties
            and any(word == fragment.change_word for _, _, word in words)
        ]
        if len(matching) != 1:
            self._say(
                "I could not identify exactly one learned change fragment "
                "that matches this sentence and scene."
            )
            return None

        fragment = matching[0]
        candidates = tuple(
            item for item in words if item[2] != fragment.change_word
        )
        if not candidates:
            self._say("I found the change word but no participant words to ground.")
            return None

        self._active_fragment = fragment
        self._changed_entity_id = changed_entity_id
        self._interpretation_properties = properties
        return self._ask("interpret", candidates)

    def _ask(
        self,
        stage: str,
        candidates: tuple[tuple[int, str, str], ...],
    ) -> UnpointedQuestion:
        self._stage = stage
        self._candidates = candidates
        self._candidate_index = 0
        self._accepted = []
        question = self._next_question()
        self._say(question.text)
        return question

    def _next_question(self) -> UnpointedQuestion:
        index, display_word, _ = self._candidates[self._candidate_index]
        if self._stage == "learning-first":
            text = (
                f'In the first example, does "{display_word}" refer to '
                "the entity whose properties changed?"
            )
            kind = "fragment-participant-first"
        elif self._stage == "learning-second":
            text = (
                f'In the second example, does "{display_word}" refer to '
                "the entity whose properties changed?"
            )
            kind = "fragment-participant-second"
        elif self._stage == "learning-change":
            text = f'Does "{display_word}" describe the change shared by both scenes?'
            kind = "fragment-change"
        else:
            text = (
                f'In this sentence, does "{display_word}" refer to '
                "the entity whose properties changed?"
            )
            kind = "fragment-participant"
        question = UnpointedQuestion(kind, index, display_word, text)
        self._pending_question = question
        return question

    def _finish_stage(
        self,
    ) -> tuple[
        UnpointedQuestion | None,
        UnpointedFragment | UnpointedInterpretation | None,
    ]:
        stage = self._stage
        accepted = tuple(self._accepted)
        self._pending_question = None

        if stage in ("learning-first", "learning-second", "learning-change"):
            if len(accepted) != 1:
                self._reject_learning()
                self._say(
                    "I could not ground exactly one candidate at this stage. "
                    "I will leave this fragment unlearned."
                )
                return None, None

            if stage == "learning-first":
                return self._ask("learning-second", self._second_participants), None

            if stage == "learning-second":
                return self._ask("learning-change", self._change_candidates), None

            _, display_word, normalized_word = accepted[0]
            fragment = UnpointedFragment(normalized_word, self._learning_properties)
            if fragment not in self.fragments:
                self.fragments.append(fragment)
            self._first = None
            self._clear_learning()
            self._say(
                f'I learned the fragment "{display_word}" for changes to '
                f'{", ".join(fragment.changed_properties)}.'
            )
            return None, fragment

        if stage == "interpret":
            fragment = self._active_fragment
            changed_entity_id = self._changed_entity_id
            if fragment is None or changed_entity_id is None:
                raise RuntimeError("The interpretation context is incomplete.")

            if len(accepted) != 1:
                self._clear_interpretation()
                self._say(
                    "I could not ground exactly one word to the changing entity. "
                    "I will leave this interpretation unresolved."
                )
                return None, None

            index, _, _ = accepted[0]
            interpretation = UnpointedInterpretation(
                fragment.change_word,
                index,
                changed_entity_id,
                self._interpretation_properties,
            )
            self._clear_interpretation()
            self._say(
                f'The fragment "{interpretation.change_word}" describes a change '
                f'to the entity referred to by word {index + 1}: '
                f'{", ".join(interpretation.changed_properties)}.'
            )
            return None, interpretation

        raise RuntimeError("There is no active fragment-learning stage.")

    def _reject_learning(self) -> None:
        if self._second is not None:
            self._first = self._second
        self._clear_learning()

    def _clear_learning(self) -> None:
        self._second = None
        self._learning_properties = ()
        self._first_participants = ()
        self._second_participants = ()
        self._change_candidates = ()
        self._stage = None
        self._candidates = ()
        self._candidate_index = 0
        self._accepted = []
        self._pending_question = None

    def _clear_interpretation(self) -> None:
        self._active_fragment = None
        self._changed_entity_id = None
        self._interpretation_properties = ()
        self._stage = None
        self._candidates = ()
        self._candidate_index = 0
        self._accepted = []
        self._pending_question = None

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

    @staticmethod
    def _single_change(
        observation: UnpointedObservation,
    ) -> tuple[str, tuple[str, ...]] | None:
        try:
            changes = observation.before.changes(observation.after)
        except ValueError:
            return None
        if len(changes) != 1:
            return None
        return next(iter(changes.items()))

    @staticmethod
    def _word_tokens(utterance: str) -> tuple[tuple[int, str, str], ...]:
        words: list[tuple[int, str, str]] = []
        for index, token in enumerate(tokenize(utterance)):
            display_word = token.value.strip(_EDGE_PUNCTUATION)
            normalized_word = display_word.casefold()
            if normalized_word.isalpha():
                words.append((index, display_word, normalized_word))
        return tuple(words)

    @staticmethod
    def _unique_words(
        words: tuple[tuple[int, str, str], ...],
    ) -> tuple[tuple[int, str, str], ...]:
        unique: list[tuple[int, str, str]] = []
        seen: set[str] = set()
        for item in words:
            if item[2] in seen:
                continue
            seen.add(item[2])
            unique.append(item)
        return tuple(unique)
