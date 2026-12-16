"""Inductive continuation hypotheses derived directly from a raw token prefix."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .tokens import tokenize


@dataclass(frozen=True, slots=True)
class SequenceHypothesis:
    """One reusable structural pattern that explains the observed prefix."""

    family: str
    next_symbol: str
    description: str


@dataclass(frozen=True, slots=True)
class SequenceContinuationResult:
    """A continuation hypothesis, ambiguity, or an underdetermined prefix."""

    status: str
    next_symbol: str | None = None
    hypotheses: tuple[SequenceHypothesis, ...] = ()


class RawSequenceContinuation:
    """Analyze an ordinary token prefix without a corpus or supplied goal.

    The first version recognizes two general pattern families:
    - a repeated symbolic block, observed for at least two complete cycles;
    - an integer sequence with a constant adjacent difference.

    These are inductive hypotheses, not logical entailments. A finite prefix
    cannot uniquely determine its future; callers must retain that distinction.
    """

    def continue_text(self, prefix: str) -> SequenceContinuationResult:
        """Return the next-symbol hypothesis for a raw whitespace-tokenized prefix."""
        if not isinstance(prefix, str):
            raise TypeError("Sequence prefix must be a string.")

        symbols = tuple(token.value for token in tokenize(prefix))
        hypotheses = (
            *self._repetition_hypotheses(symbols),
            *self._arithmetic_hypotheses(symbols),
        )

        if not hypotheses:
            return SequenceContinuationResult("underdetermined")

        next_symbols = {hypothesis.next_symbol for hypothesis in hypotheses}
        if len(next_symbols) != 1:
            return SequenceContinuationResult(
                "ambiguous",
                hypotheses=tuple(hypotheses),
            )

        return SequenceContinuationResult(
            "proposed",
            next_symbol=next(iter(next_symbols)),
            hypotheses=tuple(hypotheses),
        )

    @staticmethod
    def _repetition_hypotheses(
        symbols: tuple[str, ...],
    ) -> tuple[SequenceHypothesis, ...]:
        size = len(symbols)
        hypotheses: list[SequenceHypothesis] = []

        for period in range(1, size // 2 + 1):
            if all(symbols[index] == symbols[index % period] for index in range(period, size)):
                pattern = symbols[:period]
                rendered = " ".join(pattern)
                hypotheses.append(
                    SequenceHypothesis(
                        "repeating-block",
                        symbols[size % period],
                        f"The prefix follows a repeating block of {period} symbols: {rendered}.",
                    )
                )

        return tuple(hypotheses)

    @staticmethod
    def _arithmetic_hypotheses(
        symbols: tuple[str, ...],
    ) -> tuple[SequenceHypothesis, ...]:
        if len(symbols) < 3:
            return ()

        values = tuple(RawSequenceContinuation._parse_integer(symbol) for symbol in symbols)
        if any(value is None for value in values):
            return ()

        numbers = tuple(value for value in values if value is not None)
        differences = tuple(
            numbers[index] - numbers[index - 1]
            for index in range(1, len(numbers))
        )
        if not differences or any(value != differences[0] for value in differences[1:]):
            return ()

        step = differences[0]
        next_value = numbers[-1] + step
        return (
            SequenceHypothesis(
                "constant-difference",
                str(next_value),
                f"Every adjacent integer differs by {step}; the next value follows that same step.",
            ),
        )

    @staticmethod
    def _parse_integer(symbol: str) -> int | None:
        candidate = symbol[:-1] if symbol.endswith(",") else symbol
        if not re.fullmatch(r"[+-]?\d+", candidate):
            return None
        return int(candidate)
