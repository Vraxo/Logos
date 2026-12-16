import unittest

from symbolic_sequence import (
    RelationAnswer,
    RelationFact,
    RelationQuestion,
    RelationalDialogueSession,
)


def teach(session, utterance, subject, relation, object_):
    question = session.receive_fact(utterance)
    assert question.kind == "fact-subject"
    question = session.answer(subject)
    assert question.kind == "fact-relation"
    question = session.answer(relation)
    assert question.kind == "fact-object"
    question = session.answer(object_)
    assert question.kind == "fact-confirm"
    return session.answer(True)


def ask(session, utterance, subject, relation):
    question = session.receive_query(utterance)
    assert question.kind == "query-subject"
    question = session.answer(subject)
    assert question.kind == "query-relation"
    return session.answer(relation)


class RelationalDialogueSessionTests(unittest.TestCase):
    def test_learns_a_fact_and_answers_a_held_out_utterance(self):
        session = RelationalDialogueSession()
        fact = teach(
            session,
            "In the old journal, Mira owns a bicycle.",
            "Mira",
            "owns",
            "a bicycle",
        )
        self.assertEqual(fact, RelationFact("Mira", "owns", "a bicycle"))

        inflected = ask(
            session,
            "From the records, what does Mira own today?",
            "Mira",
            "own",
        )
        self.assertEqual(inflected.status, "unknown")

        answer = ask(
            session,
            "Can you list what Mira owns, based on the journal?",
            "Mira",
            "owns",
        )
        self.assertEqual(answer, RelationAnswer("found", "Mira", "owns", ("a bicycle",)))

    def test_relation_and_subject_need_not_be_at_fixed_positions(self):
        session = RelationalDialogueSession()
        teach(session, "The bicycle is owned by Mira.", "Mira", "owned by", "The bicycle")
        answer = ask(
            session,
            "According to the note, the bicycle is owned by Mira.",
            "Mira",
            "owned by",
        )
        self.assertEqual(answer.objects, ("The bicycle",))

    def test_multiple_objects_are_reported_as_ambiguous(self):
        session = RelationalDialogueSession()
        teach(session, "Mira owns a bicycle.", "Mira", "owns", "a bicycle")
        teach(session, "Mira also owns a scooter.", "Mira", "owns", "a scooter")
        answer = ask(session, "What does Mira owns in the archive?", "Mira", "owns")
        self.assertEqual(answer.status, "ambiguous")
        self.assertEqual(answer.objects, ("a bicycle", "a scooter"))

    def test_unknown_fact_is_not_guessed(self):
        session = RelationalDialogueSession()
        teach(session, "Mira owns a bicycle.", "Mira", "owns", "a bicycle")
        answer = ask(session, "What does Leo owns?", "Leo", "owns")
        self.assertEqual(answer.status, "unknown")
        self.assertEqual(answer.objects, ())

    def test_rejected_fact_is_not_stored(self):
        session = RelationalDialogueSession()
        session.receive_fact("Mira owns a bicycle.")
        session.answer("Mira")
        session.answer("owns")
        session.answer("a bicycle")
        result = session.answer(False)
        self.assertIsNone(result)
        self.assertEqual(session.facts, [])

    def test_duplicate_fact_is_stored_once(self):
        session = RelationalDialogueSession()
        teach(session, "Mira owns a bicycle.", "Mira", "owns", "a bicycle")
        teach(session, "Again, Mira owns a bicycle.", "Mira", "owns", "a bicycle")
        self.assertEqual(len(session.facts), 1)

    def test_role_answers_must_be_present_in_the_utterance(self):
        session = RelationalDialogueSession()
        question = session.receive_fact("Mira owns a bicycle.")
        question = session.answer("Leo")
        self.assertIsInstance(question, RelationQuestion)
        self.assertEqual(question.kind, "fact-subject")
        self.assertEqual(session.facts, [])

    def test_pending_question_prevents_interleaved_turns(self):
        session = RelationalDialogueSession()
        session.receive_fact("Mira owns a bicycle.")
        with self.assertRaises(RuntimeError):
            session.receive_query("What does Mira own?")
        self.assertTrue(session.awaiting_answer)

    def test_all_dialogue_and_grounding_is_in_one_stream(self):
        session = RelationalDialogueSession()
        teach(session, "Mira owns a bicycle.", "Mira", "owns", "a bicycle")
        ask(session, "What does Mira own?", "Mira", "owns")
        values = session.stream.values()
        self.assertGreaterEqual(values.count("</turn>"), 10)
        self.assertIn("<user>", values)
        self.assertIn("<assistant>", values)
        self.assertNotIn("<world>", values)


if __name__ == "__main__":
    unittest.main()
