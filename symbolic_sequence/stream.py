"""Append-only sequence shared by every conversation participant."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from .tokens import Token, tokenize


class TokenStream:
    """A single flat sequence containing text and all turn/control markers."""

    def __init__(self) -> None:
        self._tokens: list[Token] = []

    def __len__(self) -> int:
        return len(self._tokens)

    def __iter__(self) -> Iterator[Token]:
        return iter(self._tokens)

    def __getitem__(self, index: int | slice) -> Token | list[Token]:
        return self._tokens[index]

    def append(self, token: Token) -> None:
        if not isinstance(token, Token):
            raise TypeError("The stream accepts Token instances only.")
        self._tokens.append(token)

    def append_many(self, tokens: Iterable[Token]) -> None:
        for token in tokens:
            self.append(token)

    def append_text(self, text: str) -> None:
        self.append_many(tokenize(text))

    def append_turn(self, speaker: str, text: str) -> tuple[Token, ...]:
        """Tokenize and append a speaker marker, text, and turn boundary."""
        return self.append_turn_tokens(speaker, tokenize(text))

    def append_turn_tokens(
        self,
        speaker: str,
        content: Iterable[Token],
    ) -> tuple[Token, ...]:
        """Append pre-tokenized content without tokenizing it a second time."""
        if not speaker or any(character.isspace() for character in speaker):
            raise ValueError("Speaker names must be non-empty single tokens.")

        turn = (Token(f"<{speaker}>"), *tuple(content), Token("</turn>"))
        self.append_many(turn)
        return turn

    def values(self, start: int = 0, end: int | None = None) -> tuple[str, ...]:
        return tuple(token.value for token in self._tokens[start:end])
