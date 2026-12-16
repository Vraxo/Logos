"""Compose learned surface constructions against multiple scene changes."""

from __future__ import annotations

from dataclasses import dataclass

from .unpointed import (
    UnpointedConstruction,
    UnpointedInterpretation,
    UnpointedObservation,
)


@dataclass(frozen=True, slots=True)
class UnpointedComposition:
    """A complete assignment of learned phrases to observed entity changes."""

    interpretations: tuple[UnpointedInterpretation, ...]


@dataclass(frozen=True, slots=True)
class _Match:
    start: int
    end: int
    interpretation: UnpointedInterpretation


def match_compositions(
    observation: UnpointedObservation,
    constructions: tuple[UnpointedConstruction, ...] | list[UnpointedConstruction],
) -> tuple[UnpointedComposition, ...]:
    """Find non-overlapping learned phrase spans for every observed scene change.

    Phrase boundaries are not supplied. Every contiguous token window is tested
    against every learned construction. Scene property signatures constrain the
    assignment; no conjunction or clause syntax is assumed.
    """
    try:
        changes = observation.before.changes(observation.after)
    except ValueError:
        return ()

    if len(changes) < 2 or not constructions:
        return ()

    tokens = observation.tokens()
    matches_by_entity: dict[str, list[_Match]] = {
        entity_id: []
        for entity_id in changes
    }

    for construction in constructions:
        width = len(construction.pattern)
        if width == 0:
            continue
        if not construction.participant_positions:
            continue
        if not 0 <= construction.changed_participant < len(
            construction.participant_positions
        ):
            continue

        for start in range(len(tokens) - width + 1):
            window = tokens[start:start + width]
            if any(
                expected is not None and window[index] != expected
                for index, expected in enumerate(construction.pattern)
            ):
                continue

            participant_position = construction.participant_positions[
                construction.changed_participant
            ]
            if not 0 <= participant_position < width:
                continue

            changed_token_index = start + participant_position
            for entity_id, properties in changes.items():
                if properties != construction.changed_properties:
                    continue

                match = _Match(
                    start,
                    start + width,
                    UnpointedInterpretation(
                        construction.change_word,
                        changed_token_index,
                        entity_id,
                        properties,
                    ),
                )
                if match not in matches_by_entity[entity_id]:
                    matches_by_entity[entity_id].append(match)

    if any(not matches for matches in matches_by_entity.values()):
        return ()

    entity_order = sorted(
        matches_by_entity,
        key=lambda entity_id: (len(matches_by_entity[entity_id]), entity_id),
    )
    for matches in matches_by_entity.values():
        matches.sort(
            key=lambda match: (
                match.start,
                match.end,
                match.interpretation.change_word,
                match.interpretation.changed_token_index,
            )
        )

    compositions: list[UnpointedComposition] = []
    seen: set[UnpointedComposition] = set()
    selected: list[_Match] = []

    def assign(entity_index: int) -> None:
        if entity_index == len(entity_order):
            interpretations = tuple(sorted(
                (match.interpretation for match in selected),
                key=lambda item: (
                    item.changed_token_index,
                    item.change_word,
                    item.changed_entity_id,
                ),
            ))
            composition = UnpointedComposition(interpretations)
            if composition not in seen:
                seen.add(composition)
                compositions.append(composition)
            return

        entity_id = entity_order[entity_index]
        for match in matches_by_entity[entity_id]:
            if any(
                match.start < chosen.end and chosen.start < match.end
                for chosen in selected
            ):
                continue
            selected.append(match)
            assign(entity_index + 1)
            selected.pop()

    assign(0)
    return tuple(compositions)
