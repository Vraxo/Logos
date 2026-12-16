"""Observable scenes and utterance-grounding observations."""

from __future__ import annotations

from dataclasses import dataclass
import json

from .tokens import tokenize


@dataclass(frozen=True, slots=True)
class EntityState:
    entity_id: str
    properties: tuple[tuple[str, str], ...]

    @classmethod
    def create(cls, entity_id: str, **properties: str) -> "EntityState":
        if not entity_id or any(character.isspace() for character in entity_id):
            raise ValueError("Entity IDs must be non-empty single tokens.")
        if any(not key or not value for key, value in properties.items()):
            raise ValueError("Property names and values must be non-empty.")
        return cls(entity_id, tuple(sorted(properties.items())))


@dataclass(frozen=True, slots=True)
class Scene:
    entities: tuple[EntityState, ...]

    @classmethod
    def create(cls, *entities: EntityState) -> "Scene":
        ids = [entity.entity_id for entity in entities]
        if len(ids) != len(set(ids)):
            raise ValueError("Scene entity IDs must be unique.")
        return cls(tuple(sorted(entities, key=lambda entity: entity.entity_id)))

    def entity_map(self) -> dict[str, EntityState]:
        return {entity.entity_id: entity for entity in self.entities}

    def changes(self, after: "Scene") -> dict[str, tuple[str, ...]]:
        """Return changed property names for each changed entity."""
        before_map = self.entity_map()
        after_map = after.entity_map()
        if before_map.keys() != after_map.keys():
            raise ValueError("Scenes must contain the same entities.")

        changes: dict[str, tuple[str, ...]] = {}
        for entity_id, before_entity in before_map.items():
            before_properties = dict(before_entity.properties)
            after_properties = dict(after_map[entity_id].properties)
            changed = tuple(sorted(
                key
                for key in before_properties.keys() | after_properties.keys()
                if before_properties.get(key) != after_properties.get(key)
            ))
            if changed:
                changes[entity_id] = changed
        return changes

    def to_json(self) -> str:
        """Serialize the observed scene into one token-safe JSON value."""
        value = {
            entity.entity_id: dict(entity.properties)
            for entity in self.entities
        }
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )


@dataclass(frozen=True, slots=True)
class Observation:
    utterance: str
    before: Scene
    after: Scene
    referents: tuple[tuple[int, str], ...]

    @classmethod
    def create(
        cls,
        utterance: str,
        before: Scene,
        after: Scene,
        referents: dict[int, str],
    ) -> "Observation":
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
        if len(referents) < 2:
            raise ValueError("At least two entity-word pointing signals are required.")

        scene_ids = before.entity_map().keys()
        grounded: list[tuple[int, str]] = []
        for index, entity_id in referents.items():
            if not isinstance(index, int) or index < 0 or index >= len(tokens):
                raise ValueError(f"Referent token index is outside the utterance: {index!r}")
            if entity_id not in scene_ids:
                raise ValueError(f"Unknown scene entity: {entity_id}")
            grounded.append((index, entity_id))

        if len({index for index, _ in grounded}) != len(grounded):
            raise ValueError("A token can point to only one entity.")
        if len({entity_id for _, entity_id in grounded}) != len(grounded):
            raise ValueError("Each pointed entity must occupy a distinct token position.")

        return cls(utterance, before, after, tuple(sorted(grounded)))

    def tokens(self) -> tuple[str, ...]:
        return tuple(token.value.casefold() for token in tokenize(self.utterance))

    def referent_map(self) -> dict[int, str]:
        return dict(self.referents)
