import unittest

from symbolic_sequence import EntityState, Scene, UnpointedComposition, UnpointedMultiSession


def two_entity_scene(first_id, second_id, changed=None, property_name="position"):
    def entity(entity_id, index):
        position = "1" if entity_id == changed and property_name == "position" else "0"
        color = "green" if entity_id == changed and property_name == "color" else (
            "red" if index == 0 else "blue"
        )
        return EntityState.create(entity_id, position=position, color=color)

    return Scene.create(entity(first_id, 0), entity(second_id, 1))


def learn_construction(session, word, property_name, changed_participant):
    first_before = two_entity_scene("mira", "box")
    first_changed = "mira" if changed_participant == 0 else "box"
    first_after = two_entity_scene("mira", "box", first_changed, property_name)

    second_before = two_entity_scene("theo", "crate")
    second_changed = "theo" if changed_participant == 0 else "crate"
    second_after = two_entity_scene("theo", "crate", second_changed, property_name)

    session.teach(f"Mira {word} the box", first_before, first_after)
    question = session.teach(f"Theo {word} the crate", second_before, second_after)
    assert question is not None

    answers = (True, True, True) if changed_participant == 0 else (
        False, True, True, True
    )
    result = None
    for answer in answers:
        question, result = session.answer(answer)
    assert result is not None


def composed_scene(after=False):
    return Scene.create(
        EntityState.create(
            "mira",
            position="1" if after else "0",
            color="red",
        ),
        EntityState.create("box", position="0", color="blue"),
        EntityState.create(
            "lamp",
            position="0",
            color="green" if after else "yellow",
        ),
    )


def ambiguous_scene(after=False):
    return Scene.create(
        EntityState.create("lina", position="1" if after else "0"),
        EntityState.create("chest", position="0"),
        EntityState.create("owen", position="1" if after else "0"),
        EntityState.create("desk", position="0"),
    )


class UnpointedCompositionTests(unittest.TestCase):
    def test_composes_two_independently_learned_changes(self):
        session = UnpointedMultiSession()
        learn_construction(session, "daxes", "position", 0)
        learn_construction(session, "wugs", "color", 1)

        result = session.interpret_composition(
            "Mira daxes the box while Mira wugs the lamp",
            composed_scene(),
            composed_scene(after=True),
        )

        self.assertIsInstance(result, UnpointedComposition)
        self.assertEqual(len(result.interpretations), 2)
        self.assertEqual(
            [
                (
                    item.change_word,
                    item.changed_token_index,
                    item.changed_entity_id,
                    item.changed_properties,
                )
                for item in result.interpretations
            ],
            [
                ("daxes", 0, "mira", ("position",)),
                ("wugs", 8, "lamp", ("color",)),
            ],
        )

    def test_asks_when_two_phrase_to_change_assignments_fit(self):
        session = UnpointedMultiSession()
        learn_construction(session, "daxes", "position", 0)

        question = session.interpret_composition(
            "Lina daxes the chest and Owen daxes the desk",
            ambiguous_scene(),
            ambiguous_scene(after=True),
        )

        self.assertEqual(question.kind, "composition")
        self.assertIn('entity "lina"', question.text)
        next_question, result = session.answer(False)

        self.assertEqual(next_question.kind, "composition")
        self.assertIsNone(result)

        next_question, result = session.answer(True)

        self.assertIsNone(next_question)
        self.assertIsInstance(result, UnpointedComposition)
        self.assertEqual(
            {
                (item.changed_token_index, item.changed_entity_id)
                for item in result.interpretations
            },
            {(0, "owen"), (5, "lina")},
        )
        self.assertFalse(session.awaiting_answer)

    def test_does_not_reuse_one_phrase_for_two_scene_changes(self):
        session = UnpointedMultiSession()
        learn_construction(session, "daxes", "position", 0)
        before = Scene.create(
            EntityState.create("lina", position="0"),
            EntityState.create("chest", position="0"),
        )
        after = Scene.create(
            EntityState.create("lina", position="1"),
            EntityState.create("chest", position="1"),
        )

        result = session.interpret_composition(
            "Lina daxes the chest",
            before,
            after,
        )

        self.assertIsNone(result)
        self.assertFalse(session.awaiting_answer)

    def test_rejects_an_unlearned_scene_change_signature(self):
        session = UnpointedMultiSession()
        learn_construction(session, "daxes", "position", 0)
        before = Scene.create(
            EntityState.create("lina", position="0"),
            EntityState.create("chest", position="0", color="blue"),
            EntityState.create("owen", position="0"),
        )
        after = Scene.create(
            EntityState.create("lina", position="1"),
            EntityState.create("chest", position="0", color="blue"),
            EntityState.create("owen", position="0", color="green"),
        )

        result = session.interpret_composition(
            "Lina daxes the chest and Owen daxes the desk",
            before,
            after,
        )

        self.assertIsNone(result)

    def test_composition_questions_and_observation_share_the_token_stream(self):
        session = UnpointedMultiSession()
        learn_construction(session, "daxes", "position", 0)

        session.interpret_composition(
            "Lina daxes the chest and Owen daxes the desk",
            ambiguous_scene(),
            ambiguous_scene(after=True),
        )
        session.answer(False)
        session.answer(True)

        values = session.stream.values()
        self.assertIn("Lina", values)
        self.assertIn("<world>", values)
        self.assertIn("<assistant>", values)
        self.assertIn("yes", values)
        self.assertIn("no", values)
        self.assertNotIn("<pointing>", values)


if __name__ == "__main__":
    unittest.main()
