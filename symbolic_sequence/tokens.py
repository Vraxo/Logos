"""Uniform tokens for text and control markers."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Token:
    """One item in the sequence; text and control markers share this type."""

    value: str

    def __post_init__(self) -> None:
        if not self.value:
            raise ValueError("Token values cannot be empty.")


_TEXT_TOKEN_PATTERN = re.compile(
    r"<[^>\s]+>|[\w]+(?:['’][\w]+)*|[.,!?;:()\[\]{}\"“”‘’]|[^\s]",
    re.UNICODE,
)
_CLOSING_PUNCTUATION = frozenset(".,!?;:%)]}»”’")
_OPENING_PUNCTUATION = frozenset("([{«“‘")


def tokenize(text: str) -> tuple[Token, ...]:
    """Split on whitespace while preserving protocol markers as single tokens."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    return tuple(Token(value) for value in text.split())


def tokenize_text(text: str) -> tuple[Token, ...]:
    """Split natural-language words and punctuation into separate tokens."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    return tuple(Token(value) for value in _TEXT_TOKEN_PATTERN.findall(text))


def render(tokens: Iterable[Token]) -> str:
    """Render tokens as text, attaching punctuation to the appropriate word."""
    output = ""
    previous = ""
    for token in tokens:
        value = token.value
        if not output or value in _CLOSING_PUNCTUATION or previous in _OPENING_PUNCTUATION:
            output += value
        else:
            output += " " + value
        previous = value
    return output
