import unittest

from symbolic_sequence import Atom, SequenceEngine, SymbolicConversationModel, Token, UnsupportedInputError


class SequenceEngineTests(unittest.TestCase):
    def test_turns_share_one_flat_token_sequence(self):
        engine = SequenceEngine()
        engine.append_user("+ box color red")
        engine.append_user("? box color")
        self.assertEqual(
            engine.stream.values(),
            (
                "<user>", "+", "box", "color", "red", "</turn>",
                "<user>", "?", "box", "color", "</turn>",
            ),
        )

    def test_continuation_is_generated_one_token_at_a_time(self):
        engine = SequenceEngine()
        engine.append_user("+ box color dark red")
        engine.append_user("? box color")

        self.assertEqual(engine.predict_next_token(), Token("<assistant>"))
        self.assertEqual(engine.continue_one(), Token("<assistant>"))
        self.assertEqual(engine.predict_next_token(), Token("dark"))
        self.assertEqual(engine.continue_one(), Token("dark"))
        self.assertEqual(engine.predict_next_token(), Token("red"))
        self.assertEqual(engine.continue_one(), Token("red"))
        self.assertEqual(engine.predict_next_token(), Token("</turn>"))
        self.assertEqual(engine.continue_one(), Token("</turn>"))
        self.assertIsNone(engine.predict_next_token())

        self.assertEqual(
            engine.stream.values()[-4:],
            ("<assistant>", "dark", "red", "</turn>"),
        )

    def test_generate_response_completes_the_same_continuation(self):
        engine = SequenceEngine()
        engine.append_user("+ box color red")
        engine.append_user("? box color")

        self.assertEqual(engine.generate_response(), "red")
        self.assertIsNone(engine.generate_response())

    def test_new_value_replaces_previous_fact(self):
        engine = SequenceEngine()
        engine.append_user("+ box color red")
        engine.append_user("+ box color blue")
        engine.append_user("? box color")

        self.assertEqual(engine.generate_response(), "blue")

    def test_retracted_fact_is_not_guessed(self):
        engine = SequenceEngine()
        engine.append_user("+ box color red")
        engine.append_user("- box color")
        engine.append_user("? box color")

        self.assertIsNone(engine.predict_next_token())
        self.assertIsNone(engine.generate_response())

    def test_relation_vocabulary_is_not_hardcoded(self):
        engine = SequenceEngine()
        engine.append_user("+ laptop weight 1.4kg")
        engine.append_user("? laptop weight")

        self.assertEqual(engine.generate_response(), "1.4kg")

    def test_invalid_input_does_not_enter_the_stream(self):
        engine = SequenceEngine()
        with self.assertRaises(UnsupportedInputError):
            engine.append_user("+ box color")

        self.assertEqual(len(engine.stream), 0)

    def test_user_cannot_inject_protocol_markers(self):
        engine = SequenceEngine()
        with self.assertRaises(UnsupportedInputError):
            engine.append_user("+ box color <tool_call>")

        self.assertEqual(len(engine.stream), 0)

    def test_cannot_start_a_new_turn_mid_continuation(self):
        engine = SequenceEngine()
        engine.append_user("+ box color red")
        engine.append_user("? box color")
        engine.continue_one()

        with self.assertRaises(RuntimeError):
            engine.append_user("+ box color blue")

    def test_legacy_adapter_uses_the_supplied_conversation_model(self):
        model = SymbolicConversationModel()
        engine = SequenceEngine(model)

        engine.append_user("+ box color dark red")

        self.assertIs(engine.model, model)
        self.assertIs(engine.stream, model.stream)
        self.assertIs(engine.state, model.knowledge)
        self.assertIn(
            Atom("color", ("box", "dark red")),
            model.knowledge.facts(),
        )

    def test_legacy_answers_use_the_shared_symbolic_continuation(self):
        model = SymbolicConversationModel()
        engine = SequenceEngine(model)
        engine.append_user("+ box color dark red")
        engine.append_user("? box color")

        self.assertTrue(model.has_continuation)
        self.assertEqual(Token("<assistant>"), engine.predict_next_token())
        self.assertEqual("dark red", engine.generate_response())
        self.assertEqual(
            ("<assistant>", "dark", "red", "</turn>"),
            model.stream.values()[-4:],
        )
        self.assertIs(engine.stream, model.stream)

    def test_reset_clears_the_shared_model_instead_of_a_private_state(self):
        model = SymbolicConversationModel()
        engine = SequenceEngine(model)
        engine.append_user("+ box color red")
        old_stream = engine.stream

        engine.reset()

        self.assertIsNot(old_stream, engine.stream)
        self.assertIs(engine.stream, model.stream)
        self.assertIs(engine.state, model.knowledge)
        self.assertFalse(engine.state.query("color(box,red)"))
        self.assertTrue(engine.state.query("sits_on(cat,mat)"))


if __name__ == "__main__":
    unittest.main()
