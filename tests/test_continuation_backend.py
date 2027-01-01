import unittest
from io import StringIO

from chat import run_chat
from symbolic_sequence import SymbolicConversationModel, SymbolicLanguageContinuation
from symbolic_sequence.continuation_backend import (
    BACKENDS,
    CONTINUATION_TYPES,
    DEFAULT_BACKEND,
    create_continuation,
    validate_backend,
)
from symbolic_sequence.ir_continuation import IRSymbolicContinuation
from symbolic_sequence.stream import TokenStream
from symbolic_sequence.symbolic_continuation import Expression, SymbolicContinuation


def _generate_turns(model, turns):
    responses = []
    for turn in turns:
        result = model.respond_to(turn)
        responses.append(result.text)
    return responses, tuple(token.value for token in model.stream)


class BackendSelectionTests(unittest.TestCase):
    def test_python_is_the_default_everywhere(self):
        self.assertEqual(DEFAULT_BACKEND, "python")
        self.assertEqual(BACKENDS, ("python", "ir"))
        model = SymbolicConversationModel()
        self.assertEqual(model.continuation_backend, "python")
        self.assertEqual(model.language.continuation_backend, "python")
        self.assertIsInstance(model.language.continuation_for_prefix(model.stream), SymbolicContinuation)

    def test_ir_is_an_explicit_opt_in_for_both_paths(self):
        model = SymbolicConversationModel(continuation_backend="ir")
        self.assertEqual(model.continuation_backend, "ir")
        self.assertEqual(model.language.continuation_backend, "ir")
        self.assertIsInstance(model.language.continuation_for_prefix(model.stream), IRSymbolicContinuation)

    def test_unknown_and_non_string_backends_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_backend("gpu")
        with self.assertRaises(TypeError):
            validate_backend(None)
        with self.assertRaises(ValueError):
            SymbolicConversationModel(continuation_backend="CUDA")
        with self.assertRaises(ValueError):
            SymbolicLanguageContinuation(continuation_backend="")

    def test_factory_passes_options_through_to_the_selected_kernel(self):
        stream = TokenStream()
        for backend, kind in (("python", SymbolicContinuation), ("ir", IRSymbolicContinuation)):
            kernel = create_continuation(backend, Expression("A"), (), stream=stream, maximum_depth=7)
            self.assertIsInstance(kernel, kind)
            self.assertIs(kernel.stream, stream)
        self.assertEqual(set(CONTINUATION_TYPES), {SymbolicContinuation, IRSymbolicContinuation})

    def test_reset_keeps_the_selected_backend(self):
        model = SymbolicConversationModel(continuation_backend="ir")
        model.reset()
        self.assertEqual(model.continuation_backend, "ir")
        self.assertEqual(model.language.continuation_backend, "ir")


class BackendIntegrationTests(unittest.TestCase):
    def test_prefix_continuation_matches_across_backends(self):
        for prefix in ("the cat sat on the", "the dog sat on a"):
            outputs = {}
            for backend in BACKENDS:
                model = SymbolicConversationModel(continuation_backend=backend)
                result = model.continue_prefix(prefix)
                outputs[backend] = (result.text, tuple(token.value for token in model.stream))
            self.assertEqual(outputs["ir"], outputs["python"], prefix)

    def test_start_continuation_accepts_ir_kernels_on_the_shared_stream_only(self):
        model = SymbolicConversationModel(continuation_backend="ir")
        model.start_continuation(create_continuation("ir", Expression("ConversationResponse"), (), stream=model.stream))
        self.assertTrue(model.has_continuation)
        model.reset()
        with self.assertRaises(ValueError):
            model.start_continuation(create_continuation("ir", Expression("X"), (), stream=TokenStream()))
        with self.assertRaises(TypeError):
            model.start_continuation(object())

    def test_multi_turn_dialogue_with_live_knowledge_matches_across_backends(self):
        turns = [
            "The cat sat on the mat.",
            "Where is the cat?",
            "The dog sat on the rug.",
            "Is the dog on the rug?",
        ]
        results = {}
        for backend in BACKENDS:
            model = SymbolicConversationModel(continuation_backend=backend)
            results[backend] = _generate_turns(model, turns)
        self.assertEqual(results["ir"], results["python"])

    def test_premise_rule_on_the_real_conversation_knowledge_matches_across_backends(self):
        # The default conversation knowledge already uses tool_effect with two arities.
        # The IR backend must still answer premises over it, exactly like the reference.
        from symbolic_sequence import Atom, SequenceRewriteRule, Terminal, Variable

        rule = SequenceRewriteRule(
            "owned-item",
            Expression("Says", (Variable("who"),)),
            (Terminal(Variable("thing")),),
            (Atom("owns", ("?who", "?thing")),),
        )
        outcomes = {}
        for backend in BACKENDS:
            model = SymbolicConversationModel(continuation_backend=backend)
            model.knowledge.add_fact("owns(Mira, bicycle)")
            continuation = create_continuation(
                backend, Expression("Says", ("Mira",)), (rule,),
                knowledge=model.knowledge, stream=model.stream,
            )
            model.start_continuation(continuation)
            result = model.generate_response()
            outcomes[backend] = (result.text, tuple(token.value for token in model.stream))
        self.assertEqual(outcomes["ir"], outcomes["python"])
        self.assertIn("bicycle", outcomes["ir"][1])

    def test_chat_runs_with_the_ir_backend_and_matches_python(self):
        script = [":continue the cat sat on the", ":quit"]
        transcripts = {}
        for backend in BACKENDS:
            output = []
            remaining = iter(script)
            run_chat(lambda _: next(remaining), output.append, continuation_backend=backend)
            transcripts[backend] = output
        self.assertEqual(transcripts["ir"], transcripts["python"])


if __name__ == "__main__":
    unittest.main()
