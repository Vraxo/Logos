from __future__ import annotations

import unittest

from symbolic_sequence.inference import Atom, InferenceEngine
from symbolic_sequence.physical_world import PhysicalWorld


class PhysicalWorldTests(unittest.TestCase):
    def setUp(self) -> None:
        self.world = PhysicalWorld()

    def test_transfer_moves_the_same_item_between_containers(self):
        self.assertTrue(self.world.contain("glass", "water"))

        self.assertTrue(self.world.transfer("water", "bottle"))

        self.assertEqual((), self.world.contents("glass"))
        self.assertEqual(("water",), self.world.contents("bottle"))
        self.assertEqual("bottle", self.world.container_of("water"))

    def test_transfer_requires_an_existing_source_container(self):
        self.assertFalse(self.world.transfer("water", "bottle"))
        self.assertEqual((), self.world.contents("bottle"))

    def test_an_item_cannot_be_in_two_containers(self):
        self.assertTrue(self.world.contain("glass", "water"))
        self.assertFalse(self.world.contain("bottle", "water"))
        self.assertEqual("glass", self.world.container_of("water"))

    def test_nested_containment_is_preserved_when_a_container_moves(self):
        self.assertTrue(self.world.contain("room", "cabinet"))
        self.assertTrue(self.world.contain("cabinet", "glass"))
        self.assertTrue(self.world.contain("glass", "water"))

        self.assertTrue(self.world.transfer("cabinet", "truck"))

        self.assertTrue(self.world.is_inside("water", "truck"))
        self.assertTrue(self.world.is_inside("glass", "truck"))
        self.assertEqual(("glass",), self.world.contents("cabinet"))

    def test_recursive_contents_include_nested_items(self):
        self.assertTrue(self.world.contain("cupboard", "bottle"))
        self.assertTrue(self.world.contain("bottle", "water"))

        self.assertEqual(("bottle",), self.world.contents("cupboard"))
        self.assertEqual(("bottle", "water"), self.world.contents("cupboard", recursive=True))

    def test_containment_rejects_cycles(self):
        self.assertTrue(self.world.contain("box", "small_box"))
        self.assertFalse(self.world.contain("small_box", "box"))
        self.assertFalse(self.world.transfer("box", "small_box"))

    def test_put_places_a_detached_item_into_a_container(self):
        self.assertTrue(self.world.put("key", "drawer"))

        self.assertEqual(("key",), self.world.contents("drawer"))

    def test_put_moves_an_item_from_its_existing_container(self):
        self.assertTrue(self.world.contain("box", "key"))

        self.assertTrue(self.world.put("key", "drawer"))

        self.assertEqual((), self.world.contents("box"))
        self.assertEqual(("key",), self.world.contents("drawer"))

    def test_remove_detaches_an_item_without_destroying_it(self):
        self.assertTrue(self.world.contain("box", "key"))

        self.assertTrue(self.world.remove("key", "box"))

        self.assertEqual((), self.world.contents("box"))
        self.assertIsNone(self.world.container_of("key"))

    def test_remove_requires_the_item_to_be_in_the_named_source(self):
        self.assertTrue(self.world.contain("box", "key"))

        self.assertFalse(self.world.remove("key", "drawer"))

        self.assertEqual(("key",), self.world.contents("box"))

    def test_quantity_can_be_set_and_decremented(self):
        self.assertTrue(self.world.set_quantity("bowl", "apple", 3))

        self.assertTrue(self.world.remove_quantity("bowl", "apple", 1))

        self.assertEqual(2, self.world.quantity_in("bowl", "apple"))

    def test_add_quantity_accumulates_existing_count(self):
        self.assertTrue(self.world.set_quantity("bowl", "apple", 3))

        self.assertTrue(self.world.add_quantity("bowl", "apple", 2))

        self.assertEqual(5, self.world.quantity_in("bowl", "apple"))

    def test_quantity_transfer_preserves_total_count(self):
        self.assertTrue(self.world.set_quantity("bowl", "apple", 3))

        self.assertTrue(self.world.transfer_quantity("bowl", "box", "apple", 1))

        self.assertEqual(2, self.world.quantity_in("bowl", "apple"))
        self.assertEqual(1, self.world.quantity_in("box", "apple"))

    def test_quantity_transfer_rejects_insufficient_source_without_mutation(self):
        self.assertTrue(self.world.set_quantity("bowl", "apple", 1))

        self.assertFalse(self.world.transfer_quantity("bowl", "box", "apple", 2))

        self.assertEqual(1, self.world.quantity_in("bowl", "apple"))
        self.assertIsNone(self.world.quantity_in("box", "apple"))

    def test_quantity_cannot_become_negative(self):
        self.assertTrue(self.world.set_quantity("bowl", "apple", 1))

        self.assertFalse(self.world.remove_quantity("bowl", "apple", 2))

        self.assertEqual(1, self.world.quantity_in("bowl", "apple"))

    def test_zero_quantity_removes_the_item_type_from_the_container(self):
        self.assertTrue(self.world.set_quantity("bowl", "apple", 1))
        self.assertTrue(self.world.remove_quantity("bowl", "apple", 1))

        self.assertIsNone(self.world.quantity_in("bowl", "apple"))
        self.assertEqual((), self.world.contents("bowl"))

    def test_entity_properties_can_be_updated_and_queried(self):
        self.world.set_property("lamp", "power", "off")
        self.assertEqual("off", self.world.property_value("lamp", "power"))

        self.world.set_property("lamp", "power", "on")

        self.assertEqual("on", self.world.property_value("lamp", "power"))
        self.assertIsNone(self.world.property_value("lamp", "state"))

    def test_contents_are_stably_ordered(self):
        self.assertTrue(self.world.contain("box", "zebra"))
        self.assertTrue(self.world.contain("box", "apple"))

        self.assertEqual(("apple", "zebra"), self.world.contents("box"))

    def test_multiple_world_views_share_the_same_inference_facts(self):
        another_view = PhysicalWorld(self.world.knowledge)

        self.assertTrue(self.world.contain("box", "key"))

        self.assertEqual("box", another_view.container_of("key"))
        self.assertIn(
            Atom("contains", ("box", "key")),
            self.world.knowledge.facts(),
        )

    def test_physical_facts_can_be_used_by_general_inference_rules(self):
        self.world.knowledge.add_rule(
            "located_in(?item, ?container) <- contains(?container, ?item)"
        )
        self.assertTrue(self.world.contain("drawer", "key"))

        self.assertEqual(
            ({"?container": "drawer"},),
            self.world.knowledge.query("located_in(key, ?container)"),
        )

    def test_quantity_and_property_state_are_ordinary_inference_facts(self):
        self.assertTrue(self.world.set_quantity("bowl", "apple", 3))
        self.world.set_property("lamp", "power", "off")

        self.assertIn(
            Atom("quantity", ("bowl", "apple", "3")),
            self.world.knowledge.facts(),
        )
        self.assertIn(
            Atom("property", ("lamp", "power", "off")),
            self.world.knowledge.facts(),
        )

    def test_clear_removes_only_dynamic_physical_facts(self):
        self.world.knowledge.add_fact_atom(Atom("sits_on", ("cat", "mat")))
        self.world.contain("box", "key")
        self.world.set_quantity("bowl", "apple", 2)
        self.world.set_property("lamp", "power", "off")

        self.world.clear()

        self.assertEqual((), self.world.contents("box"))
        self.assertIsNone(self.world.quantity_in("bowl", "apple"))
        self.assertIsNone(self.world.property_value("lamp", "power"))
        self.assertIn(
            Atom("sits_on", ("cat", "mat")),
            self.world.knowledge.facts(),
        )


if __name__ == "__main__":
    unittest.main()
