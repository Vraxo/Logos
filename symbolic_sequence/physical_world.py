"""Physical-world operations over the shared first-order knowledge base."""

from __future__ import annotations

from .inference import Atom, InferenceEngine


class PhysicalWorld:
    """A query/update view over an InferenceEngine, never a private world store.

    Containment, quantities, and properties are ordinary typed facts. Multiple
    PhysicalWorld views over the same engine therefore observe the same state,
    and all of it is visible to the model's general inference mechanism.
    """

    _CONTAINMENT = "contains"
    _QUANTITY = "quantity"
    _PROPERTY = "property"

    def __init__(self, knowledge: InferenceEngine | None = None) -> None:
        if knowledge is not None and not isinstance(knowledge, InferenceEngine):
            raise TypeError("Physical-world knowledge must be an InferenceEngine.")
        self.knowledge = knowledge if knowledge is not None else InferenceEngine()

    def contain(self, container: str, item: str) -> bool:
        """Assert that an item is directly inside a container."""
        self._validate_entity(container)
        self._validate_entity(item)
        if container == item or self._would_create_cycle(item, container):
            return False

        current = self.container_of(item)
        if current is not None and current != container:
            return False

        self.knowledge.add_fact_atom(Atom(self._CONTAINMENT, (container, item)))
        return True

    def transfer(self, item: str, destination: str) -> bool:
        """Move an existing item to another container without changing identity."""
        self._validate_entity(item)
        self._validate_entity(destination)
        source = self.container_of(item)
        if source is None or source == destination:
            return False
        if self._would_create_cycle(item, destination):
            return False

        self.knowledge.retract_fact_atom(Atom(self._CONTAINMENT, (source, item)))
        self.knowledge.add_fact_atom(Atom(self._CONTAINMENT, (destination, item)))
        return True

    def put(self, item: str, destination: str) -> bool:
        """Place an uncontained item or move a contained item into a destination."""
        self._validate_entity(item)
        self._validate_entity(destination)
        if self.container_of(item) is None:
            return self.contain(destination, item)
        return self.transfer(item, destination)

    def remove(self, item: str, source: str) -> bool:
        """Remove an item from a known immediate container."""
        self._validate_entity(item)
        self._validate_entity(source)
        fact = Atom(self._CONTAINMENT, (source, item))
        return self.knowledge.retract_fact_atom(fact)

    def set_quantity(self, container: str, item: str, quantity: int) -> bool:
        """Set a positive count of an item type in a container."""
        self._validate_entity(container)
        self._validate_entity(item)
        if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity < 1:
            return False

        self._remove_quantity_facts(container, item)
        self.knowledge.add_fact_atom(
            Atom(self._QUANTITY, (container, item, str(quantity)))
        )
        return True

    def add_quantity(self, container: str, item: str, quantity: int) -> bool:
        """Add a positive count of an item type to a container."""
        self._validate_entity(container)
        self._validate_entity(item)
        if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity < 1:
            return False
        current = self.quantity_in(container, item) or 0
        return self.set_quantity(container, item, current + quantity)

    def remove_quantity(self, container: str, item: str, quantity: int) -> bool:
        """Remove a count from a container without allowing negative quantities."""
        self._validate_entity(container)
        self._validate_entity(item)
        if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity < 1:
            return False
        current = self.quantity_in(container, item)
        if current is None or current < quantity:
            return False
        remaining = current - quantity
        if remaining == 0:
            self._remove_quantity_facts(container, item)
            return True
        return self.set_quantity(container, item, remaining)

    def transfer_quantity(
        self,
        source: str,
        destination: str,
        item: str,
        quantity: int,
    ) -> bool:
        """Move a quantity atomically between containers."""
        self._validate_entity(source)
        self._validate_entity(destination)
        self._validate_entity(item)
        if (
            source == destination
            or isinstance(quantity, bool)
            or not isinstance(quantity, int)
            or quantity < 1
        ):
            return False

        available = self.quantity_in(source, item)
        if available is None or available < quantity:
            return False

        destination_quantity = self.quantity_in(destination, item) or 0
        remaining = available - quantity

        self.set_quantity(destination, item, destination_quantity + quantity)
        if remaining == 0:
            self._remove_quantity_facts(source, item)
        else:
            self.set_quantity(source, item, remaining)
        return True

    def quantity_in(self, container: str, item: str) -> int | None:
        """Return the known quantity of an item type in a container."""
        self._validate_entity(container)
        self._validate_entity(item)
        answers = self.knowledge.query_atom(
            Atom(self._QUANTITY, (container, item, "?quantity"))
        )
        if not answers:
            return None
        values = {answer["?quantity"] for answer in answers}
        if len(values) != 1:
            return None
        try:
            quantity = int(next(iter(values)))
        except ValueError:
            return None
        return quantity if quantity > 0 else None

    def set_property(self, entity: str, property_name: str, value: str) -> None:
        """Set an entity property to a symbolic value."""
        self._validate_entity(entity)
        self._validate_entity(property_name)
        self._validate_entity(value)
        self._remove_property_facts(entity, property_name)
        self.knowledge.add_fact_atom(
            Atom(self._PROPERTY, (entity, property_name, value))
        )

    def property_value(self, entity: str, property_name: str) -> str | None:
        """Return the current value of an entity property, if known."""
        self._validate_entity(entity)
        self._validate_entity(property_name)
        answers = self.knowledge.query_atom(
            Atom(self._PROPERTY, (entity, property_name, "?value"))
        )
        values = {answer["?value"] for answer in answers}
        return next(iter(values)) if len(values) == 1 else None

    def contents(
        self,
        container: str,
        *,
        recursive: bool = False,
    ) -> tuple[str, ...]:
        """Return direct contents, or every nested item, in stable order."""
        self._validate_entity(container)
        if not recursive:
            direct_items = {
                answer["?item"]
                for answer in self.knowledge.query_atom(
                    Atom(self._CONTAINMENT, (container, "?item"))
                )
            }
            direct_items.update(
                answer["?item"]
                for answer in self.knowledge.query_atom(
                    Atom(self._QUANTITY, (container, "?item", "?quantity"))
                )
                if self._positive_integer(answer["?quantity"])
            )
            return tuple(sorted(direct_items))

        all_items = {
            answer["?item"]
            for answer in self.knowledge.query_atom(
                Atom(self._CONTAINMENT, ("?parent", "?item"))
            )
            if self.is_inside(answer["?item"], container)
        }
        all_items.update(
            answer["?item"]
            for answer in self.knowledge.query_atom(
                Atom(self._QUANTITY, ("?parent", "?item", "?quantity"))
            )
            if self._positive_integer(answer["?quantity"])
            and (
                answer["?parent"] == container
                or self.is_inside(answer["?parent"], container)
            )
        )
        return tuple(sorted(all_items))

    def is_inside(self, item: str, container: str) -> bool:
        """Return whether an item is directly or transitively inside a container."""
        self._validate_entity(item)
        self._validate_entity(container)
        current = self.container_of(item)
        visited: set[str] = set()
        while current is not None and current not in visited:
            if current == container:
                return True
            visited.add(current)
            current = self.container_of(current)
        return False

    def container_of(self, item: str) -> str | None:
        """Return an item's immediate container, if it has one."""
        self._validate_entity(item)
        answers = self.knowledge.query_atom(
            Atom(self._CONTAINMENT, ("?container", item))
        )
        containers = {answer["?container"] for answer in answers}
        return next(iter(containers)) if len(containers) == 1 else None

    def clear(self) -> None:
        """Remove dynamic physical-state facts while preserving all other knowledge."""
        for fact in self.knowledge.facts():
            if fact.predicate in {self._CONTAINMENT, self._QUANTITY, self._PROPERTY}:
                self.knowledge.retract_fact_atom(fact)

    def snapshot(self) -> tuple[Atom, ...]:
        """Capture dynamic physical facts for an atomic multi-effect update."""
        return tuple(
            fact
            for fact in self.knowledge.facts()
            if fact.predicate in {self._CONTAINMENT, self._QUANTITY, self._PROPERTY}
        )

    def restore(self, snapshot: tuple[Atom, ...]) -> None:
        """Restore a prior physical-state snapshot in the same inference engine."""
        if not isinstance(snapshot, tuple) or any(
            not isinstance(fact, Atom)
            or fact.predicate not in {self._CONTAINMENT, self._QUANTITY, self._PROPERTY}
            for fact in snapshot
        ):
            raise ValueError("A physical-world snapshot contains invalid facts.")
        self.clear()
        for fact in snapshot:
            self.knowledge.add_fact_atom(fact)

    def _remove_quantity_facts(self, container: str, item: str) -> None:
        answers = self.knowledge.query_atom(
            Atom(self._QUANTITY, (container, item, "?quantity"))
        )
        for answer in answers:
            self.knowledge.retract_fact_atom(
                Atom(self._QUANTITY, (container, item, answer["?quantity"]))
            )

    def _remove_property_facts(self, entity: str, property_name: str) -> None:
        answers = self.knowledge.query_atom(
            Atom(self._PROPERTY, (entity, property_name, "?value"))
        )
        for answer in answers:
            self.knowledge.retract_fact_atom(
                Atom(self._PROPERTY, (entity, property_name, answer["?value"]))
            )

    def _would_create_cycle(self, item: str, destination: str) -> bool:
        current: str | None = destination
        visited: set[str] = set()
        while current is not None and current not in visited:
            if current == item:
                return True
            visited.add(current)
            current = self.container_of(current)
        return False

    @staticmethod
    def _positive_integer(value: str) -> bool:
        try:
            return int(value) > 0
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _validate_entity(value: str) -> None:
        if not isinstance(value, str) or not value or any(character.isspace() for character in value):
            raise ValueError("Physical entity IDs must be non-empty single tokens.")
