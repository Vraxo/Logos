import json
import unittest
from unittest.mock import patch

from symbolic_sequence import Atom, Expression, SymbolicConversationModel, SymbolicLanguageContinuation, Token


class SymbolicConversationModelTests(unittest.TestCase):
    def setUp(self):
        self.model = SymbolicConversationModel()

    def test_receive_prepares_prediction_without_mutating_the_stream(self):
        self.model.receive("Did the cat sit on the mat?")
        before = self.model.stream.values()

        prediction = self.model.predict_next_token()

        self.assertEqual("ready", prediction.status)
        self.assertEqual(Token("<assistant>"), prediction.token)
        self.assertEqual(before, self.model.stream.values())

    def test_interpretation_is_triggered_once_by_the_shared_prediction_kernel(self):
        with patch.object(
            self.model.dialogue,
            "plan",
            wraps=self.model.dialogue.plan,
        ) as interpret:
            self.model.receive("Did the cat sit on the mat?")

            self.assertIsNone(self.model.last_plan)
            interpret.assert_not_called()

            first = self.model.predict_next_token()
            second = self.model.predict_next_token()

            self.assertEqual("ready", first.status)
            self.assertEqual("ready", second.status)
            self.assertEqual(Token("<assistant>"), first.token)
            interpret.assert_called_once()

    def test_advance_commits_exactly_one_assistant_token(self):
        self.model.receive("Did the cat sit on the mat?")
        before = len(self.model.stream)

        decision = self.model.advance()

        self.assertEqual("ready", decision.status)
        self.assertEqual(Token("<assistant>"), decision.token)
        self.assertEqual(before + 1, len(self.model.stream))
        self.assertEqual("<assistant>", self.model.stream.values()[-1])

    def test_language_and_physical_world_share_one_general_knowledge_base(self):
        self.assertIs(self.model.language.knowledge, self.model.knowledge)
        self.assertIs(self.model.dialogue._physical_world.knowledge, self.model.knowledge)
        self.assertTrue(self.model.knowledge.query("sits_on(cat,mat)"))

        self.model.dialogue._physical_world.contain("box", "key")

        self.assertTrue(
            self.model.knowledge.query_atom(
                Atom("contains", ("box", "key"))
            )
        )

    def test_normal_dialogue_is_generated_into_the_shared_stream(self):
        result = self.model.respond_to("Did the cat sit on the mat?")

        self.assertEqual("complete", result.status)
        self.assertEqual("Yes.", result.text)
        self.assertEqual(
            ("<assistant>", "Yes", ".", "</turn>"),
            self.model.stream.values()[-4:],
        )
        self.assertIs(self.model.knowledge.stream, self.model.stream)

    def test_conversation_generation_does_not_precompute_a_full_realization(self):
        with patch.object(
            SymbolicLanguageContinuation,
            "realize_meaning",
            side_effect=AssertionError("whole-sentence realization must not be used"),
        ):
            result = self.model.respond_to("Did the cat sit on the mat?")

        self.assertEqual("complete", result.status)
        self.assertEqual("Yes.", result.text)
        self.assertEqual(
            ("<assistant>", "Yes", ".", "</turn>"),
            self.model.stream.values()[-4:],
        )

    def test_declarative_confirmation_remains_silent(self):
        result = self.model.respond_to("The cat sat on the mat.")

        self.assertEqual("suppressed", result.status)
        self.assertEqual("", result.text)
        self.assertEqual(
            ("<user>", "The", "cat", "sat", "on", "the", "mat.", "</turn>"),
            self.model.stream.values(),
        )

    def test_follow_up_questions_use_the_same_discourse_context(self):
        first = self.model.respond_to("The cat sat on the mat.")
        second = self.model.respond_to("Where did it sit?")

        self.assertEqual("suppressed", first.status)
        self.assertEqual("complete", second.status)
        self.assertEqual("The cat sat on the mat.", second.text)

    def test_create_file_request_generates_a_generic_resource_name_and_tool_call(self):
        executed = []
        self.model.register_tool(
            "create_file",
            lambda arguments: executed.append(dict(arguments))
            or {"status": "created", "path": arguments["path"]},
            required_fields=("path",),
            allowed_fields=("path", "content"),
            effects=(Atom("entity_exists", ("file",)),),
            defaults={"content": ""},
            requires_confirmation=False,
        )

        generated = self.model.respond_to("Create a file.")

        self.assertEqual("complete", generated.status)
        self.assertEqual("tool_call", generated.response_type)
        self.assertEqual("create_file", generated.tool_name)
        self.assertEqual((), generated.missing_arguments)
        self.assertIn("<tool_call>", self.model.stream.values())

        results = self.model.dispatch_tools()
        self.assertEqual(
            [{"path": "new_file.txt", "content": ""}],
            executed,
        )
        self.assertEqual(
            {"status": "created", "path": "new_file.txt"},
            results[0].value,
        )

        response = self.model.respond_to_tool_results()
        self.assertEqual("complete", response.status)
        self.assertEqual("tool_result", response.response_type)
        self.assertEqual("Created new_file.txt.", response.text)
        self.assertIn("<tool_result>", self.model.stream.values())

    def test_named_file_request_captures_path_and_quoted_content_compositionally(self):
        requests = (
            ('Create a file named notes.txt containing "Hello, world!".', "notes.txt", "Hello, world!"),
            ('Create a file named reports/2026/summary.md containing "Line one, line two!".', "reports/2026/summary.md", "Line one, line two!"),
            ('Create a file named archive/Release-Notes_v2.md containing "MiXeD case: Keep 100% & punctuation!".', "archive/Release-Notes_v2.md", "MiXeD case: Keep 100% & punctuation!"),
        )

        for request, expected_path, expected_content in requests:
            with self.subTest(request=request):
                model = SymbolicConversationModel()
                executed = []
                model.register_tool(
                    "create_file",
                    lambda arguments: executed.append(dict(arguments))
                    or {"status": "created", "path": arguments["path"]},
                    required_fields=("path",),
                    allowed_fields=("path", "content"),
                    effects=(Atom("entity_exists", ("file",)),),
                    defaults={"content": ""},
                    requires_confirmation=False,
                )

                generated = model.respond_to(request)

                self.assertEqual("complete", generated.status)
                self.assertEqual("tool_call", generated.response_type)
                self.assertEqual("create_file", generated.tool_name)
                results = model.dispatch_tools()
                self.assertEqual(
                    [{"path": expected_path, "content": expected_content}],
                    executed,
                )
                self.assertEqual(
                    {"status": "created", "path": expected_path},
                    results[0].value,
                )
                self.assertIn("<tool_call>", model.stream.values())
                self.assertIn("<tool_result>", model.stream.values())

    def test_clarification_construction_generalizes_to_other_parameter_names(self):
        self.model.begin_continuation(
            Expression("ClarificationResponse", ("destination",)),
            (),
            rule_provider=self.model._conversation_rules_for,
        )
        result = self.model.generate_response()

        self.assertEqual("complete", result.status)
        self.assertEqual("What destination should I use?", result.text)
        self.assertEqual(
            ("<assistant>", "What", "destination", "should", "I", "use", "?", "</turn>"),
            self.model.stream.values(),
        )

    def test_tool_catalog_capabilities_are_available_as_shared_facts(self):
        self.assertTrue(self.model.knowledge.query_atom(
            Atom("tool_effect", ("create_file", "entity_exists", "file"))
        ))
        self.assertTrue(self.model.knowledge.query_atom(
            Atom("tool_parameter", ("create_file", "path", "required"))
        ))
        self.assertTrue(self.model.knowledge.query_atom(
            Atom(
                "tool_parameter_fallback",
                ("create_file", "path", "resource_name", "new_", ".txt"),
            )
        ))

    def test_tool_results_are_appended_to_the_same_conversation_stream(self):
        self.model.register_tool(
            "echo",
            lambda arguments: {"value": arguments["value"]},
            required_fields=("value",),
            allowed_fields=("value",),
        )
        self.model.stream.append_turn_tokens(
            "assistant",
            (
                Token("<tool_call>"),
                Token("echo"),
                Token('{"value":"shared"}'),
                Token("</tool_call>"),
            ),
        )

        results = self.model.dispatch_tools()

        self.assertEqual(1, len(results))
        self.assertEqual({"value": "shared"}, results[0].value)
        self.assertEqual(
            (
                "<tool_result>",
                "echo",
                '{"value":"shared"}',
                "</tool_result>",
            ),
            self.model.stream.values()[-4:],
        )
        self.assertIs(self.model.knowledge.stream, self.model.stream)

    def test_tool_capabilities_are_published_as_shared_inference_facts(self):
        self.model.register_tool(
            "write_file",
            lambda arguments: {"created": arguments["path"]},
            required_fields=("path",),
            allowed_fields=("path", "content"),
            effects=(Atom("entity_exists", ("file",)),),
            argument_sources={"path": "path"},
            defaults={"content": ""},
            requires_confirmation=False,
        )

        self.assertTrue(
            self.model.knowledge.query_atom(
                Atom("tool_effect", ("write_file", "entity_exists", "file"))
            )
        )
        self.assertTrue(
            self.model.knowledge.query_atom(
                Atom("tool_parameter", ("write_file", "path", "required"))
            )
        )
        self.assertTrue(
            self.model.knowledge.query_atom(
                Atom("tool_parameter_default", ("write_file", "content", '""'))
            )
        )

    def test_next_token_kernel_generates_and_executes_arguments_sequentially(self):
        executed = []
        self.model.register_tool(
            "write_file",
            lambda arguments: executed.append(dict(arguments)) or {"created": arguments["path"]},
            required_fields=("path",),
            allowed_fields=("path", "content"),
            effects=(Atom("entity_exists", ("file",)),),
            argument_sources={"path": "path"},
            defaults={"content": ""},
            requires_confirmation=False,
        )
        self.model.begin_tool_goal(
            Atom("entity_exists", ("file",)),
            {"path": "notes  with spaces.txt", "content": "hello world"},
            user_text="Create notes with spaces.txt.",
        )
        before = self.model.stream.values()

        prediction = self.model.predict_next_token()
        self.assertEqual("ready", prediction.status)
        self.assertEqual(Token("<assistant>"), prediction.token)
        self.assertEqual(before, self.model.stream.values())

        generated = self.model.generate_response()

        expected_call = (
            "<assistant>",
            "<tool_call>",
            "write_file",
            "(",
            "path",
            "=",
            '"notes',
            r"\u0020with",
            'spaces.txt"',
            ",",
            "content",
            "=",
            '"hello',
            'world"',
            ")",
            "</tool_call>",
            "</turn>",
        )
        self.assertEqual("complete", generated.status)
        self.assertEqual("tool_call", generated.response_type)
        self.assertEqual("write_file", generated.tool_name)
        self.assertEqual(expected_call, self.model.stream.values()[-len(expected_call):])
        self.assertEqual(expected_call, tuple(token.value for token in generated.generated_tokens))
        self.assertEqual("path", generated.generated_tokens[4].value)
        self.assertEqual("content", generated.generated_tokens[10].value)
        self.assertNotIn(
            '{"content":"hello world","path":"notes  with spaces.txt"}',
            self.model.stream.values(),
        )

        results = self.model.dispatch_tools()

        self.assertEqual(1, len(results))
        self.assertEqual(
            [{"path": "notes  with spaces.txt", "content": "hello world"}],
            executed,
        )
        self.assertEqual(
            {"created": "notes  with spaces.txt"},
            results[0].value,
        )
        self.assertEqual("<tool_result>", self.model.stream.values()[-4])

    def test_incomplete_generated_tool_call_is_never_dispatched(self):
        executed = []
        self.model.register_tool(
            "write_file",
            lambda arguments: executed.append(dict(arguments)) or {"created": True},
            required_fields=("path",),
            allowed_fields=("path",),
            effects=(Atom("entity_exists", ("file",)),),
            requires_confirmation=False,
        )
        self.model.begin_tool_goal(
            Atom("entity_exists", ("file",)),
            {"path": "notes.txt"},
        )

        result = self.model.generate_response(maximum_tokens=4)

        self.assertEqual("generation_limit", result.status)
        self.assertEqual("tool_call", result.response_type)
        self.assertIn("<tool_call>", self.model.stream.values())
        self.assertNotIn("</tool_call>", self.model.stream.values())
        self.assertEqual((), self.model.dispatch_tools())
        self.assertEqual([], executed)
        self.assertNotIn("<tool_result>", self.model.stream.values())

    def test_argument_values_are_predicted_only_after_their_field_names(self):
        self.model.register_tool(
            "write_file",
            lambda arguments: arguments,
            required_fields=("path",),
            allowed_fields=("path",),
            effects=(Atom("entity_exists", ("file",)),),
            requires_confirmation=False,
        )
        self.model.begin_tool_goal(
            Atom("entity_exists", ("file",)),
            {"path": "notes.txt"},
        )

        expected_prefix = (
            "<assistant>",
            "<tool_call>",
            "write_file",
            "(",
            "path",
            "=",
        )
        for expected in expected_prefix:
            decision = self.model.advance()
            self.assertEqual("ready", decision.status)
            self.assertEqual(expected, decision.token.value)

        before_value = self.model.stream.values()
        prediction = self.model.predict_next_token()

        self.assertEqual("ready", prediction.status)
        self.assertEqual('"notes.txt"', prediction.token.value)
        self.assertEqual(before_value, self.model.stream.values())

    def test_natural_language_goal_derives_required_tool_input_from_shared_facts(self):
        self.model.register_tool(
            "create_file",
            lambda arguments: {"created": arguments["path"]},
            required_fields=("path",),
            allowed_fields=("path",),
            effects=(Atom("entity_exists", ("file",)),),
            requires_confirmation=True,
        )

        result = self.model.respond_to("Create a file.")

        self.assertEqual("needs_confirmation", result.status)
        self.assertEqual("tool_call", result.response_type)
        self.assertEqual((), result.missing_arguments)
        self.assertEqual("create_file", result.tool_name)
        self.assertNotIn("<tool_call>", self.model.stream.values())

    def test_missing_tool_arguments_generate_a_generic_clarification(self):
        self.model.register_tool(
            "write_file",
            lambda arguments: arguments,
            required_fields=("path",),
            allowed_fields=("path",),
            effects=(Atom("entity_exists", ("file",)),),
            requires_confirmation=False,
        )
        self.model.begin_tool_goal(Atom("entity_exists", ("file",)))

        result = self.model.generate_response()

        self.assertEqual("complete", result.status)
        self.assertEqual("What path should I use?", result.text)
        self.assertEqual(("path",), result.missing_arguments)
        self.assertEqual("write_file", result.tool_name)
        self.assertIn("<assistant>", self.model.stream.values())
    def test_confirmation_requirement_blocks_tool_call_generation(self):
        self.model.register_tool(
            "write_file",
            lambda arguments: arguments,
            required_fields=("path",),
            allowed_fields=("path",),
            effects=(Atom("entity_exists", ("file",)),),
        )
        self.model.begin_tool_goal(
            Atom("entity_exists", ("file",)),
            {"path": "notes.txt"},
        )

        result = self.model.generate_response()

        self.assertEqual("needs_confirmation", result.status)
        self.assertEqual("write_file", result.tool_name)
        self.assertEqual((), result.generated_tokens)
        self.assertNotIn("<tool_call>", self.model.stream.values())

    def test_multiple_matching_tools_preserve_ambiguity_without_selecting_one(self):
        for name in ("write_file_a", "write_file_b"):
            self.model.register_tool(
                name,
                lambda arguments: arguments,
                required_fields=("path",),
                allowed_fields=("path",),
                effects=(Atom("entity_exists", ("file",)),),
                requires_confirmation=False,
            )
        self.model.begin_tool_goal(
            Atom("entity_exists", ("file",)),
            {"path": "notes.txt"},
        )

        result = self.model.generate_response()

        self.assertEqual("ambiguous", result.status)
        self.assertSetEqual(
            {"write_file_a", "write_file_b"},
            set(result.alternatives),
        )
        self.assertEqual((), result.generated_tokens)
        self.assertNotIn("<tool_call>", self.model.stream.values())

    def test_reset_rebinds_every_component_to_a_fresh_shared_stream(self):
        old_stream = self.model.stream
        self.model.knowledge.add_fact("owns(Mira,bicycle)")

        self.model.reset()

        self.assertIsNot(old_stream, self.model.stream)
        self.assertIs(self.model.knowledge.stream, self.model.stream)
        self.assertIs(self.model.language.knowledge, self.model.knowledge)
        self.assertIs(self.model.dialogue._physical_world.knowledge, self.model.knowledge)
        self.assertEqual(0, len(self.model.stream))
        self.assertEqual((), self.model.knowledge.query("owns(Mira,bicycle)"))
        self.assertTrue(self.model.knowledge.query("sits_on(cat,mat)"))

    def test_explicit_prefix_suffix_is_emitted_into_the_conversation_stream(self):
        result = self.model.continue_prefix("the cat sat")

        self.assertEqual("complete", result.status)
        self.assertEqual("on the mat.", result.text)
        self.assertIn("<assistant>", self.model.stream.values())
        self.assertTrue(self.model.stream.values()[-1] == "</turn>")
        self.assertEqual(
            ("<user>", ":continue", "the", "cat", "sat", "</turn>"),
            self.model.stream.values()[:6],
        )

    def test_prefix_generation_does_not_precompute_a_complete_suffix(self):
        with patch.object(
            SymbolicLanguageContinuation,
            "generate_text",
            side_effect=AssertionError("prefix suffix must not be precomputed"),
        ):
            result = self.model.continue_prefix("the cat sat")

        self.assertEqual("complete", result.status)
        self.assertEqual("on the mat.", result.text)

    def test_prefix_generation_preserves_ambiguity_without_selecting_a_word(self):
        result = self.model.continue_prefix("the cat")

        self.assertEqual("ambiguous", result.status)
        self.assertSetEqual(
            {"chased", "chases", "is", "sat", "sits"},
            {candidate.split()[0] for candidate in result.alternatives},
        )
        self.assertEqual((), result.generated_tokens)
        self.assertEqual("</turn>", self.model.stream.values()[-1])
        self.assertFalse(any(
            token in {"chased", "chases", "is", "sat", "sits"}
            for token in self.model.stream.values()
        ))



if __name__ == "__main__":
    unittest.main()
