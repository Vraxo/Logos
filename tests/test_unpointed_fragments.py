import unittest

from symbolic_sequence import (
    EntityState,
    Scene,
    UnpointedFragment,
    UnpointedFragmentSession,
    UnpointedInterpretation,
)


def scene(first_id, second_id, changed=None, property_name="position"):
    def state(entity_id):
        return EntityState.create(
            entity_id,
            position="1" if entity_id == changed and property_name == "position" else "0",
            color="blue" if entity_id == changed and property_name == "color" else "red",
        )

    return Scene.create(state(first_id), state(second_id))


def learn_fragment(session):
    session.teach(
        "Mira daxes the box",
        scene("first-mira", "first-box"),
        scene("first-mira", "first-box", "first-mira"),
    )
    question = session.teach(
        "Before dawn, the crate daxes Theo twice",
        scene("second-crate", "second-theo"),
        scene("second-crate", "second-theo", "second-theo"),
    )
    assert question is not None

    answers = (
        True, False,                         # Mira / box
        False, False, False, True, False,   # Before / dawn / crate / Theo / twice
        True, False,                         # daxes / the
    )
    result = None
    for answer in answers:
        question, result = session.answer(answer)
    assert isinstance(result, UnpointedFragment)


class UnpointedFragmentTests(unittest.TestCase):
    def test_learns_shared_fragment_across_different_order_and_context(self):
        session = UnpointedFragmentSession()
        learn_fragment(session)

        self.assertEqual(
            session.fragments,
            [UnpointedFragment("daxes", ("position",))],
        )
        self.assertFalse(session.awaiting_answer)

    def test_transfers_to_new_order_and_surrounding_words(self):
        session = UnpointedFragmentSession()
        learn_fragment(session)

        question = session.interpret(
            "At sunrise, lamp daxes Lina beside the cabin",
            scene("held-lamp", "held-lina"),
            scene("held-lamp", "held-lina", "held-lina"),
        )

        self.assertEqual(question.kind, "fragment-participant")
        self.assertEqual(question.word, "At")
        answers = (False, False, False, True, False, False, False)
        result = None
        for answer in answers:
            question, result = session.answer(answer)

        self.assertIsInstance(result, UnpointedInterpretation)
        self.assertEqual(result.change_word, "daxes")
        self.assertEqual(result.changed_token_index, 4)
        self.assertEqual(result.changed_entity_id, "held-lina")
        self.assertEqual(result.changed_properties, ("position",))

    def test_does_not_match_an_unknown_change_word(self):
        session = UnpointedFragmentSession()
        learn_fragment(session)

        result = session.interpret(
            "Lina wugs lamp",
            scene("held-lina", "held-lamp"),
            scene("held-lina", "held-lamp", "held-lina"),
        )

        self.assertIsNone(result)
        self.assertFalse(session.awaiting_answer)

    def test_does_not_match_a_different_property_signature(self):
        session = UnpointedFragmentSession()
        learn_fragment(session)

        result = session.interpret(
            "Lina daxes lamp",
            scene("held-lina", "held-lamp"),
            scene("held-lina", "held-lamp", "held-lina", "color"),
        )

        self.assertIsNone(result)
        self.assertFalse(session.awaiting_answer)

    def test_ambiguous_participant_grounding_stays_unresolved(self):
        session = UnpointedFragmentSession()
        learn_fragment(session)

        question = session.interpret(
            "Lina daxes lamp",
            scene("held-lina", "held-lamp"),
            scene("held-lina", "held-lamp", "held-lina"),
        )
        self.assertEqual(question.kind, "fragment-participant")

        next_question, result = session.answer(True)
        self.assertEqual(next_question.word, "lamp")
        self.assertIsNone(result)

        next_question, result = session.answer(True)
        self.assertIsNone(next_question)
        self.assertIsNone(result)
        self.assertFalse(session.awaiting_answer)

    def test_unknown_answer_and_new_turn_do_not_mutate_pending_state(self):
        session = UnpointedFragmentSession()
        session.teach(
            "Mira daxes the box",
            scene("first-mira", "first-box"),
            scene("first-mira", "first-box", "first-mira"),
        )
        question = session.teach(
            "Before dawn, the crate daxes Theo twice",
            scene("second-crate", "second-theo"),
            scene("second-crate", "second-theo", "second-theo"),
        )
        self.assertIsNotNone(question)
        stream_length = len(session.stream)

        with self.assertRaises(RuntimeError):
            session.interpret(
                "Lina daxes lamp",
                scene("held-lina", "held-lamp"),
                scene("held-lina", "held-lamp", "held-lina"),
            )

        with self.assertRaises(RuntimeError):
            session.teach(
                "A new example",
                scene("new-a", "new-b"),
                scene("new-a", "new-b", "new-a"),
            )

        with self.assertRaises(TypeError):
            session.answer("yes")

        self.assertEqual(len(session.stream), stream_length)
        self.assertEqual(session.pending_question, question)

    def test_can_learn_another_fragment_after_the_first(self):
        session = UnpointedFragmentSession()
        learn_fragment(session)

        session.teach(
            "Mira wugs the box",
            scene("third-mira", "third-box"),
            scene("third-mira", "third-box", "third-mira", "color"),
        )
        question = session.teach(
            "Theo wugs the crate",
            scene("fourth-theo", "fourth-crate"),
            scene("fourth-theo", "fourth-crate", "fourth-theo", "color"),
        )
        self.assertEqual(question.kind, "fragment-participant-first")

        result = None
        for answer in (True, False, True, False, True, False):
            question, result = session.answer(answer)

        self.assertEqual(
            session.fragments,
            [
                UnpointedFragment("daxes", ("position",)),
                UnpointedFragment("wugs", ("color",)),
            ],
        )
        self.assertIsInstance(result, UnpointedFragment)

    def test_observations_and_grounding_share_one_stream(self):
        session = UnpointedFragmentSession()
        learn_fragment(session)
        question = session.interpret(
            "At sunrise, lamp daxes Lina beside the cabin",
            scene("held-lamp", "held-lina"),
            scene("held-lamp", "held-lina", "held-lina"),
        )
        for answer in (False, False, False, True, False, False, False):
            question, result = session.answer(answer)

        values = session.stream.values()
        self.assertIn("<user>", values)
        self.assertIn("<world>", values)
        self.assertIn("<assistant>", values)
        self.assertIn("yes", values)
        self.assertIn("no", values)
        self.assertNotIn("<pointing>", values)


if __name__ == "__main__":
    unittest.main()
