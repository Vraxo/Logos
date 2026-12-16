"""Retain and correct lexical references across ordinary conversation turns."""

from __future__ import annotations

from dataclasses import dataclass

from .stream import TokenStream
from .tokens import Token, tokenize


_EDGE_PUNCTUATION = ".,!?;:()[]{}\"'"


@dataclass(frozen=True, slots=True)
class DialogueQuestion:
    kind: str
    text: str


@dataclass(frozen=True, slots=True)
class ReferenceBinding:
    alias: str
    referent: str


@dataclass(frozen=True, slots=True)
class ConversationResolution:
    utterance: str
    resolved_utterance: str
    references: tuple[ReferenceBinding, ...]
    confirmed: bool


class ConversationSession:
    """Learn explicit reference links and reuse them across later utterances.

    The session does not parse sentence structure or infer what a speaker means.
    It stores raw turns, asks the speaker to identify back-references, validates
    that the chosen referent appeared earlier, and applies confirmed lexical
    substitutions in later turns. A rejected interpretation can be corrected
    and the correction is used on subsequent turns.
    """

    def __init__(self) -> None:
        self.stream = TokenStream()
        self.history: list[str] = []
        self.resolutions: list[ConversationResolution] = []
        self._references: dict[tuple[str, ...], str] = {}
        self._current: str | None = None
        self._current_resolved = ""
        self._current_bindings: tuple[ReferenceBinding, ...] = ()
        self._state: str | None = None
        self._pending_question: DialogueQuestion | None = None
        self._pending_alias: tuple[str, ...] | None = None
        self._pending_alias_display = ""
        self._pending_mapping: tuple[tuple[str, ...], str] | None = None
        self._correction_alias: tuple[str, ...] | None = None

    @property
    def awaiting_answer(self) -> bool:
        return self._pending_question is not None

    @property
    def pending_question(self) -> DialogueQuestion | None:
        return self._pending_question

    @property
    def references(self) -> dict[str, str]:
        """Return a readable copy of learned lexical reference mappings."""
        return {
            " ".join(alias): referent
            for alias, referent in self._references.items()
        }

    def receive(
        self,
        utterance: str,
    ) -> DialogueQuestion | ConversationResolution:
        """Receive one ordinary utterance without any scene or structured input."""
        if self.awaiting_answer:
            raise RuntimeError("Answer the pending question before sending another turn.")
        self._validate_utterance(utterance)

        self.stream.append_turn("user", utterance)
        self._current = utterance

        if not self.history:
            return self._finish(True)

        self._current_resolved, self._current_bindings = self._apply_references(
            utterance,
            self._references,
        )
        if self._current_bindings:
            return self._ask(
                "resolution-check",
                f'I read "{utterance}" as "{self._current_resolved}". Is that what you meant?',
            )

        return self._ask(
            "reference-check",
            "Does any word or phrase in this sentence refer to something mentioned earlier?",
        )

    def answer(
        self,
        response: str | bool,
    ) -> DialogueQuestion | ConversationResolution:
        """Answer the current clarification using yes/no or an exact phrase."""
        if not self.awaiting_answer:
            raise RuntimeError("There is no pending question to answer.")
        if isinstance(response, bool):
            answer_text = "yes" if response else "no"
        elif isinstance(response, str) and response.strip():
            answer_text = response.strip()
        else:
            raise TypeError("An answer must be a non-empty string or a boolean.")

        self.stream.append_turn("user", answer_text)

        if self._state in {
            "reference-check",
            "reference-commit",
            "more-references",
            "resolution-check",
            "correction-commit",
        }:
            affirmative = self._yes_no(answer_text)
            if affirmative is None:
                return self._repeat_yes_no()

            if self._state == "reference-check":
                if affirmative:
                    return self._ask_reference_word()
                return self._finish(True)

            if self._state == "reference-commit":
                if affirmative and self._pending_mapping is not None:
                    alias, referent = self._pending_mapping
                    self._references[alias] = referent
                    self._refresh_current()
                self._pending_mapping = None
                return self._ask_more_references()

            if self._state == "more-references":
                if affirmative:
                    return self._ask_reference_word()
                return self._finish(True)

            if self._state == "resolution-check":
                if affirmative:
                    return self._finish(True)
                return self._ask_correction_word()

            if self._state == "correction-commit":
                if affirmative and self._pending_mapping is not None:
                    alias, referent = self._pending_mapping
                    self._references[alias] = referent
                    self._refresh_current()
                    self._pending_mapping = None
                    return self._finish(True)

                self._pending_mapping = None
                self._refresh_current()
                return self._finish(False)

        if self._state == "reference-word":
            return self._accept_reference_word(answer_text)

        if self._state == "reference-target":
            return self._accept_reference_target(answer_text, correction=False)

        if self._state == "correction-word":
            return self._accept_correction_word(answer_text)

        if self._state == "correction-target":
            return self._accept_reference_target(answer_text, correction=True)

        raise RuntimeError("The dialogue has no active question.")

    def _accept_reference_word(self, display: str) -> DialogueQuestion:
        alias = self._phrase(display)
        if not alias or not self._contains(self._current or "", alias):
            return self._ask(
                "reference-word",
                "I could not find that phrase in the current sentence. Which exact word or phrase refers back?",
            )

        self._pending_alias = alias
        self._pending_alias_display = display
        return self._ask(
            "reference-target",
            f'Which earlier word or phrase does "{display}" refer to?',
        )

    def _accept_reference_target(
        self,
        display: str,
        correction: bool,
    ) -> DialogueQuestion:
        referent = self._phrase(display)
        if (
            not referent
            or referent == self._pending_alias
            or not any(self._contains(item, referent) for item in self.history)
        ):
            return self._ask(
                "correction-target" if correction else "reference-target",
                "I could not find that expression in an earlier turn. Which exact earlier word or phrase should it refer to?",
            )

        if self._pending_alias is None:
            raise RuntimeError("The reference word has not been selected.")

        self._pending_mapping = (self._pending_alias, display)
        if correction:
            proposed = dict(self._references)
            proposed[self._pending_alias] = display
            resolved, _ = self._apply_references(self._current or "", proposed)
            return self._ask(
                "correction-commit",
                f'I would revise the reading to "{resolved}". Is this correction right?',
            )

        return self._ask(
            "reference-commit",
            f'Should I remember "{self._pending_alias_display}" as referring to "{display}"?',
        )

    def _accept_correction_word(self, display: str) -> DialogueQuestion:
        alias = self._phrase(display)
        binding = next(
            (
                item
                for item in self._current_bindings
                if self._phrase(item.alias) == alias
            ),
            None,
        )
        if binding is None:
            options = ", ".join(
                f'"{item.alias}"' for item in self._current_bindings
            )
            return self._ask(
                "correction-word",
                f'Choose one of the resolved expressions ({options}). Which one was wrong?',
            )

        self._correction_alias = alias
        self._pending_alias = alias
        self._pending_alias_display = binding.alias
        self._references.pop(alias, None)
        self._refresh_current()
        return self._ask(
            "correction-target",
            f'What earlier word or phrase should "{binding.alias}" refer to instead?',
        )

    def _ask_reference_word(self) -> DialogueQuestion:
        return self._ask(
            "reference-word",
            "Which word or phrase in the current sentence refers to an earlier mention?",
        )

    def _ask_more_references(self) -> DialogueQuestion:
        return self._ask(
            "more-references",
            "Is there another word or phrase in this sentence that refers to an earlier mention?",
        )

    def _ask_correction_word(self) -> DialogueQuestion:
        options = ", ".join(
            f'"{item.alias}" -> "{item.referent}"'
            for item in self._current_bindings
        )
        return self._ask(
            "correction-word",
            f'Which resolved reference is wrong ({options})?',
        )

    def _ask(self, kind: str, text: str) -> DialogueQuestion:
        question = DialogueQuestion(kind, text)
        self._state = kind
        self._pending_question = question
        self.stream.append_turn_tokens("assistant", tokenize(text))
        return question

    def _repeat_yes_no(self) -> DialogueQuestion:
        text = "Please answer yes or no so I can keep the reference decision explicit."
        question = DialogueQuestion(self._state or "confirmation", text)
        self._pending_question = question
        self.stream.append_turn_tokens("assistant", tokenize(text))
        return question

    def _finish(self, confirmed: bool) -> ConversationResolution:
        if self._current is None:
            raise RuntimeError("There is no current utterance to finish.")

        resolved, bindings = self._apply_references(
            self._current,
            self._references,
        )
        resolution = ConversationResolution(
            self._current,
            resolved,
            bindings,
            confirmed,
        )
        self.resolutions.append(resolution)
        self.history.append(self._current)

        if bindings:
            self._say(f'I will carry this reading forward: "{resolved}".')
        else:
            self._say("I will keep this utterance in the conversation context.")

        self._clear_turn()
        return resolution

    def _refresh_current(self) -> None:
        if self._current is None:
            return
        self._current_resolved, self._current_bindings = self._apply_references(
            self._current,
            self._references,
        )

    def _clear_turn(self) -> None:
        self._current = None
        self._current_resolved = ""
        self._current_bindings = ()
        self._state = None
        self._pending_question = None
        self._pending_alias = None
        self._pending_alias_display = ""
        self._pending_mapping = None
        self._correction_alias = None

    def _say(self, text: str) -> None:
        self.stream.append_turn_tokens("assistant", tokenize(text))

    @staticmethod
    def _validate_utterance(utterance: str) -> None:
        tokens = tokenize(utterance)
        if not tokens:
            raise ValueError("An utterance cannot be empty.")
        if any(
            token.value.startswith("<") and token.value.endswith(">")
            for token in tokens
        ):
            raise ValueError("Utterances cannot contain protocol markers.")

    @staticmethod
    def _yes_no(response: str) -> bool | None:
        value = response.strip().casefold()
        if value in ("yes", "y"):
            return True
        if value in ("no", "n"):
            return False
        return None

    @classmethod
    def _apply_references(
        cls,
        utterance: str,
        references: dict[tuple[str, ...], str],
    ) -> tuple[str, tuple[ReferenceBinding, ...]]:
        tokens = tokenize(utterance)
        normalized = tuple(cls._normalize_token(token.value) for token in tokens)
        aliases = sorted(references, key=lambda item: (-len(item), item))
        output: list[str] = []
        bindings: list[ReferenceBinding] = []
        index = 0

        while index < len(tokens):
            matched = next(
                (
                    alias
                    for alias in aliases
                    if normalized[index:index + len(alias)] == alias
                ),
                None,
            )
            if matched is None:
                output.append(tokens[index].value)
                index += 1
                continue

            referent = references[matched]
            referent_tokens = [token.value for token in tokenize(referent)]
            if referent_tokens:
                trailing = cls._trailing_punctuation(tokens[index + len(matched) - 1].value)
                referent_tokens[-1] += trailing
                output.extend(referent_tokens)

            bindings.append(ReferenceBinding(
                " ".join(token.value for token in tokens[index:index + len(matched)]),
                referent,
            ))
            index += len(matched)

        return " ".join(output), tuple(bindings)

    @classmethod
    def _contains(cls, utterance: str, phrase: tuple[str, ...]) -> bool:
        words = tuple(
            normalized
            for token in tokenize(utterance)
            if (normalized := cls._normalize_token(token.value))
        )
        if not phrase or len(phrase) > len(words):
            return False
        return any(
            words[index:index + len(phrase)] == phrase
            for index in range(len(words) - len(phrase) + 1)
        )

    @classmethod
    def _phrase(cls, text: str) -> tuple[str, ...]:
        return tuple(
            normalized
            for token in tokenize(text)
            if (normalized := cls._normalize_token(token.value))
        )

    @staticmethod
    def _normalize_token(value: str) -> str:
        return value.strip(_EDGE_PUNCTUATION).casefold()

    @staticmethod
    def _trailing_punctuation(value: str) -> str:
        index = len(value)
        while index > 0 and value[index - 1] in _EDGE_PUNCTUATION:
            index -= 1
        return value[index:]
