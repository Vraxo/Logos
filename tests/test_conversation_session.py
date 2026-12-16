import unittest

from symbolic_sequence import (
    ConversationResolution,
    ConversationSession,
    DialogueQuestion,
)


def learn_two_references(session):
    first = session.receive("Mira and Leo arrived with a bicycle.")
    assert isinstance(first, ConversationResolution)

    question = session.receive("She parked it outside.")
    assert isinstance(question, DialogueQuestion)
    assert question.kind == "reference-check"

    question = session.answer(True)
    assert question.kind == "reference-word"
    question = session.answer("She")
    assert question.kind == "reference-target"
    question = session.answer("Mira")
    assert question.kind == "reference-commit"
    question = session.answer(True)
    assert question.kind == "more-references"

    question = session.answer(True)
    assert question.kind == "reference-word"
    question = session.answer("it")
    assert question.kind == "reference-target"
    question = session.answer("a bicycle")
    assert question.kind == "reference-commit"
    question = session.answer(True)
    assert question.kind == "more-references"

    result = session.answer(False)
    assert isinstance(result, ConversationResolution)
    return result


class ConversationSessionTests(unittest.TestCase):
    def test_learns_two_references_and_carries_them_into_a_later_turn(self):
        session = ConversationSession()
        result = learn_two_references(session)

        self.assertEqual(
            result.resolved_utterance,
            "Mira parked a bicycle outside.",
        )
        self.assertEqual(
            session.references,
            {
                "she": "Mira",
                "it": "a bicycle",
            },
        )

        question = session.receive("She moved it beside the gate.")
        self.assertEqual(question.kind, "resolution-check")
        self.assertIn("Mira moved a bicycle beside the gate.", question.text)

        resolution = session.answer("yes")
        self.assertIsInstance(resolution, ConversationResolution)
        self.assertEqual(
            resolution.resolved_utterance,
            "Mira moved a bicycle beside the gate.",
        )
        self.assertTrue(resolution.confirmed)

    def test_corrects_a_wrong_reference_and_uses_the_correction_later(self):
        session = ConversationSession()
        session.receive("Mira and Leo arrived with a bicycle.")
        learn_two_references_after_first_turn(session)

        question = session.receive("She waved.")
        self.assertEqual(question.kind, "resolution-check")
        question = session.answer(False)
        self.assertEqual(question.kind, "correction-word")

        question = session.answer("She")
        self.assertEqual(question.kind, "correction-target")
        question = session.answer("Leo")
        self.assertEqual(question.kind, "correction-commit")
        self.assertIn("Leo waved.", question.text)

        resolution = session.answer(True)
        self.assertEqual(resolution.resolved_utterance, "Leo waved.")
        self.assertEqual(session.references["she"], "Leo")

        question = session.receive("She left.")
        self.assertEqual(question.kind, "resolution-check")
        resolution = session.answer(True)
        self.assertEqual(resolution.resolved_utterance, "Leo left.")

    def test_rejecting_a_correction_does_not_store_it(self):
        session = ConversationSession()
        session.receive("Mira and Leo arrived with a bicycle.")
        learn_two_references_after_first_turn(session)

        question = session.receive("She waved.")
        self.assertEqual(question.kind, "resolution-check")
        question = session.answer(False)
        question = session.answer("She")
        question = session.answer("Leo")
        self.assertEqual(question.kind, "correction-commit")

        resolution = session.answer(False)
        self.assertFalse(resolution.confirmed)
        self.assertEqual(resolution.resolved_utterance, "She waved.")
        self.assertNotIn("she", session.references)

    def test_referent_must_appear_in_an_earlier_turn(self):
        session = ConversationSession()
        session.receive("Mira arrived.")
        session.receive("She waved.")

        session.answer(True)
        session.answer("She")
        question = session.answer("Unknown")
        self.assertEqual(question.kind, "reference-target")
        self.assertIn("earlier turn", question.text)
        self.assertNotIn("she", session.references)

        question = session.answer("Mira")
        self.assertEqual(question.kind, "reference-commit")
        session.answer(True)
        resolution = session.answer(False)
        self.assertEqual(resolution.resolved_utterance, "Mira waved.")

    def test_selected_reference_word_must_appear_in_current_utterance(self):
        session = ConversationSession()
        session.receive("Mira arrived.")
        session.receive("She waved.")
        session.answer(True)

        question = session.answer("bicycle")
        self.assertEqual(question.kind, "reference-word")
        self.assertIn("current sentence", question.text)

    def test_multiword_alias_is_supported(self):
        session = ConversationSession()
        session.receive("Mira arrived.")
        session.receive("That person waved.")

        session.answer(True)
        session.answer("That person")
        question = session.answer("Mira")
        self.assertEqual(question.kind, "reference-commit")

        session.answer(True)
        resolution = session.answer(False)
        self.assertEqual(resolution.resolved_utterance, "Mira waved.")

    def test_a_turn_without_prior_context_is_stored_without_a_question(self):
        session = ConversationSession()
        result = session.receive("Mira brought a bicycle.")

        self.assertIsInstance(result, ConversationResolution)
        self.assertEqual(result.utterance, result.resolved_utterance)
        self.assertEqual(result.references, ())
        self.assertFalse(session.awaiting_answer)

    def test_pending_question_blocks_new_turns_and_invalid_answer_types(self):
        session = ConversationSession()
        session.receive("Mira arrived.")
        question = session.receive("She waved.")
        self.assertEqual(question.kind, "reference-check")
        stream_length = len(session.stream)

        with self.assertRaises(RuntimeError):
            session.receive("Leo left.")

        with self.assertRaises(TypeError):
            session.answer([])

        self.assertEqual(len(session.stream), stream_length)
        self.assertEqual(session.pending_question, question)

    def test_unrecognized_yes_no_answer_does_not_advance(self):
        session = ConversationSession()
        session.receive("Mira arrived.")
        question = session.receive("She waved.")
        repeated = session.answer("perhaps")

        self.assertEqual(repeated.kind, "reference-check")
        self.assertEqual(session.pending_question, repeated)
        self.assertTrue(session.awaiting_answer)

    def test_every_turn_and_clarification_uses_one_stream_without_scene_oracle(self):
        session = ConversationSession()
        learn_two_references(session)

        values = session.stream.values()
        self.assertIn("<user>", values)
        self.assertIn("<assistant>", values)
        self.assertNotIn("<world>", values)
        self.assertNotIn("<before>", values)
        self.assertNotIn("<after>", values)
        self.assertGreaterEqual(values.count("</turn>"), 20)

    def test_historical_resolution_is_not_rewritten_after_later_correction(self):
        session = ConversationSession()
        session.receive("Mira and Leo arrived with a bicycle.")
        original = learn_two_references_after_first_turn(session)

        question = session.receive("She waved.")
        self.assertEqual(question.kind, "resolution-check")
        session.answer(False)
        session.answer("She")
        session.answer("Leo")
        updated = session.answer(True)

        self.assertEqual(original.resolved_utterance, "Mira parked a bicycle outside.")
        self.assertEqual(updated.resolved_utterance, "Leo waved.")


def learn_two_references_after_first_turn(session):
    question = session.receive("She parked it outside.")
    assert question.kind == "reference-check"
    question = session.answer(True)
    question = session.answer("She")
    question = session.answer("Mira")
    question = session.answer(True)
    question = session.answer(True)
    question = session.answer("it")
    question = session.answer("a bicycle")
    question = session.answer(True)
    resolution = session.answer(False)
    assert isinstance(resolution, ConversationResolution)
    return resolution


if __name__ == "__main__":
    unittest.main()
