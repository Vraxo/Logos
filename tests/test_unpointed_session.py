import unittest

from symbolic_sequence import EntityState, Scene, UnpointedMultiSession


def scene(first_id, second_id, moved=None):
    return Scene.create(
        EntityState.create(
            first_id,
            position="1" if first_id == moved else "0",
        ),
        EntityState.create(
            second_id,
            position="1" if second_id == moved else "0",
        ),
    )


def learn_pair(session, first_changed, second_changed):
    first_before = scene("mira", "box")
    first_after = scene("mira", "box", first_changed)
    second_before = scene("theo", "crate")
    second_after = scene("theo", "crate", second_changed)

    session.teach("Mira daxes the box", first_before, first_after)
    question = session.teach("Theo daxes the crate", second_before, second_after)
    return question


def answer_all(session, answers):
    result = None
    for answer in answers:
        question, result = session.answer(answer)
    return result


class UnpointedSessionTests(unittest.TestCase):
    def test_retains_two_constructions_in_one_stream(self):
        session = UnpointedMultiSession()

        learn_pair(session, "mira", "theo")
        answer_all(session, (True, True, True))

        self.assertEqual(len(session.constructions), 1)
        self.assertEqual(session.constructions[0].changed_participant, 0)

        learn_pair(session, "box", "crate")
        answer_all(session, (False, True, True, True))

        self.assertEqual(len(session.constructions), 2)
        self.assertEqual(
            {construction.changed_participant for construction in session.constructions},
            {0, 1},
        )
        self.assertFalse(session.learner.has_example)
        self.assertGreaterEqual(session.stream.values().count("<user>"), 6)

    def test_asks_clarifying_question_when_two_constructions_match(self):
        session = UnpointedMultiSession()
        learn_pair(session, "mira", "theo")
        answer_all(session, (True, True, True))
        learn_pair(session, "box", "crate")
        answer_all(session, (False, True, True, True))

        before = scene("lina", "chest")
        after = scene("lina", "chest", "chest")
        question = session.interpret("Lina daxes the chest", before, after)

        self.assertEqual(question.kind, "clarify")
        self.assertEqual(question.token_index, 0)
        self.assertEqual(question.word, "Lina")
        self.assertIn("Lina", question.text)

        next_question, interpretation = session.answer(False)

        self.assertIsNone(interpretation)
        self.assertEqual(next_question.kind, "clarify")
        self.assertEqual(next_question.token_index, 3)
        self.assertEqual(next_question.word, "chest")

        next_question, interpretation = session.answer(True)

        self.assertIsNone(next_question)
        self.assertEqual(interpretation.changed_token_index, 3)
        self.assertEqual(interpretation.changed_entity_id, "chest")

    def test_accepts_first_matching_interpretation(self):
        session = UnpointedMultiSession()
        learn_pair(session, "mira", "theo")
        answer_all(session, (True, True, True))
        learn_pair(session, "box", "crate")
        answer_all(session, (False, True, True, True))

        question = session.interpret(
            "Lina daxes the chest",
            scene("lina", "chest"),
            scene("lina", "chest", "lina"),
        )
        self.assertEqual(question.kind, "clarify")
        next_question, interpretation = session.answer(True)

        self.assertIsNone(next_question)
        self.assertEqual(interpretation.changed_token_index, 0)
        self.assertEqual(interpretation.changed_entity_id, "lina")

    def test_unique_construction_does_not_ask_for_clarification(self):
        session = UnpointedMultiSession()
        learn_pair(session, "mira", "theo")
        answer_all(session, (True, True, True))

        interpretation = session.interpret(
            "Lina daxes the chest",
            scene("lina", "chest"),
            scene("lina", "chest", "lina"),
        )

        self.assertEqual(interpretation.changed_token_index, 0)
        self.assertEqual(interpretation.changed_entity_id, "lina")

    def test_no_matching_construction_admits_uncertainty(self):
        session = UnpointedMultiSession()
        learn_pair(session, "mira", "theo")
        answer_all(session, (True, True, True))

        result = session.interpret(
            "Lina wugs the chest",
            scene("lina", "chest"),
            scene("lina", "chest", "lina"),
        )

        self.assertIsNone(result)

    def test_rejecting_all_clarification_candidates_leaves_it_unresolved(self):
        session = UnpointedMultiSession()
        learn_pair(session, "mira", "theo")
        answer_all(session, (True, True, True))
        learn_pair(session, "box", "crate")
        answer_all(session, (False, True, True, True))

        question = session.interpret(
            "Lina daxes the chest",
            scene("lina", "chest"),
            scene("lina", "chest", "chest"),
        )
        self.assertEqual(question.kind, "clarify")

        next_question, result = session.answer(False)
        self.assertIsNone(result)
        self.assertEqual(next_question.token_index, 3)

        next_question, result = session.answer(False)
        self.assertIsNone(next_question)
        self.assertIsNone(result)
        self.assertFalse(session.awaiting_answer)

    def test_cannot_teach_while_interpretation_is_pending(self):
        session = UnpointedMultiSession()
        learn_pair(session, "mira", "theo")
        answer_all(session, (True, True, True))
        learn_pair(session, "box", "crate")
        answer_all(session, (False, True, True, True))

        question = session.interpret(
            "Lina daxes the chest",
            scene("lina", "chest"),
            scene("lina", "chest", "chest"),
        )
        self.assertEqual(question.kind, "clarify")
        stream_length = len(session.stream)

        with self.assertRaises(RuntimeError):
            session.teach(
                "Mira daxes the box",
                scene("mira", "box"),
                scene("mira", "box", "mira"),
            )

        self.assertEqual(len(session.stream), stream_length)

    def test_entire_multi_construction_dialogue_uses_one_stream(self):
        session = UnpointedMultiSession()
        learn_pair(session, "mira", "theo")
        answer_all(session, (True, True, True))
        learn_pair(session, "box", "crate")
        answer_all(session, (False, True, True, True))
        session.interpret(
            "Lina daxes the chest",
            scene("lina", "chest"),
            scene("lina", "chest", "chest"),
        )
        session.answer(False)
        session.answer(True)

        values = session.stream.values()
        self.assertIn("<user>", values)
        self.assertIn("<world>", values)
        self.assertIn("<assistant>", values)
        self.assertNotIn("<pointing>", values)
        self.assertGreaterEqual(values.count("</turn>"), 20)


if __name__ == "__main__":
    unittest.main()
