import unittest

from symbolic_sequence import Token, TokenStream, ToolCallError, ToolRegistry


class ToolRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = ToolRegistry()
        self.registry.register(
            "add",
            lambda arguments: arguments["left"] + arguments["right"],
            required_fields=("left", "right"),
            allowed_fields=("left", "right"),
        )

    def test_dispatches_completed_call_from_assistant_text(self):
        stream = TokenStream()
        stream.append_turn(
            "assistant",
            '<tool_call> add {"left":2,"right":3} </tool_call>',
        )

        results = self.registry.dispatch(stream)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].name, "add")
        self.assertEqual(results[0].value, 5)
        self.assertEqual(
            stream.values()[-4:],
            ("<tool_result>", "add", "5", "</tool_result>"),
        )

    def test_dispatches_sequentially_generated_arguments(self):
        stream = TokenStream()
        stream.append_turn_tokens(
            "assistant",
            (
                Token("<tool_call>"),
                Token("add"),
                Token("("),
                Token("left"),
                Token("="),
                Token("2"),
                Token(","),
                Token("right"),
                Token("="),
                Token("3"),
                Token(")"),
                Token("</tool_call>"),
            ),
        )

        results = self.registry.dispatch(stream)

        self.assertEqual(1, len(results))
        self.assertEqual(5, results[0].value)
        self.assertEqual(
            ("<tool_result>", "add", "5", "</tool_result>"),
            stream.values()[-4:],
        )

    def test_dispatches_multi_token_json_string_with_delimiters(self):
        registry = ToolRegistry()
        registry.register(
            "write",
            lambda arguments: arguments["content"],
            required_fields=("content",),
            allowed_fields=("content",),
        )
        stream = TokenStream()
        stream.append_turn_tokens(
            "assistant",
            (
                Token("<tool_call>"),
                Token("write"),
                Token("("),
                Token("content"),
                Token("="),
                Token('"Hello,'),
                Token("(world)"),
                Token("and"),
                Token('goodbye"'),
                Token(")"),
                Token("</tool_call>"),
            ),
        )

        results = registry.dispatch(stream)

        self.assertEqual(1, len(results))
        self.assertEqual("Hello, (world) and goodbye", results[0].value)

    def test_incomplete_sequential_argument_call_is_not_executed(self):
        stream = TokenStream()
        stream.append_turn_tokens(
            "assistant",
            (
                Token("<tool_call>"),
                Token("add"),
                Token("("),
                Token("left"),
                Token("="),
                Token("2"),
                Token(","),
                Token("right"),
                Token("="),
                Token("3"),
            ),
        )

        self.assertEqual((), self.registry.dispatch(stream))

    def test_malformed_sequential_argument_is_rejected(self):
        stream = TokenStream()
        stream.append_turn_tokens(
            "assistant",
            (
                Token("<tool_call>"),
                Token("add"),
                Token("left"),
                Token("="),
                Token("not-json"),
                Token(","),
                Token("right"),
                Token("="),
                Token("3"),
                Token(")"),
                Token("</tool_call>"),
            ),
        )

        with self.assertRaises(ToolCallError):
            self.registry.dispatch(stream)

    def test_duplicate_sequential_argument_is_rejected(self):
        stream = TokenStream()
        stream.append_turn_tokens(
            "assistant",
            (
                Token("<tool_call>"),
                Token("add"),
                Token("left"),
                Token("="),
                Token("2"),
                Token(","),
                Token("left"),
                Token("="),
                Token("3"),
                Token(")"),
                Token("</tool_call>"),
            ),
        )

        with self.assertRaises(ToolCallError):
            self.registry.dispatch(stream)

    def test_tool_call_in_user_turn_is_not_executed(self):
        stream = TokenStream()
        stream.append_turn(
            "user",
            '<tool_call> add {"left":2,"right":3} </tool_call>',
        )

        self.assertEqual(self.registry.dispatch(stream), ())

    def test_incomplete_call_is_waited_on(self):
        stream = TokenStream()
        stream.append_turn(
            "assistant",
            '<tool_call> add {"left":2,"right":3}',
        )

        self.assertEqual(self.registry.dispatch(stream), ())

    def test_call_cannot_cross_an_assistant_turn_boundary(self):
        stream = TokenStream()
        stream.append_turn(
            "assistant",
            '<tool_call> add {"left":2,"right":3}',
        )
        stream.append_turn("assistant", "</tool_call>")

        self.assertEqual(self.registry.dispatch(stream), ())

    def test_same_call_is_not_executed_twice(self):
        stream = TokenStream()
        stream.append_turn(
            "assistant",
            '<tool_call> add {"left":2,"right":3} </tool_call>',
        )

        first = self.registry.dispatch(stream)
        second = self.registry.dispatch(stream)

        self.assertEqual(len(first), 1)
        self.assertEqual(second, ())

    def test_handler_failure_is_appended_as_a_structured_tool_result(self):
        def fail(arguments):
            raise OSError("workspace is read-only")

        registry = ToolRegistry()
        registry.register("write", fail)
        stream = TokenStream()
        stream.append_turn(
            "assistant",
            "<tool_call> write {} </tool_call>",
        )

        results = registry.dispatch(stream)

        self.assertEqual(1, len(results))
        self.assertEqual(
            {"status": "error", "error": "workspace is read-only"},
            results[0].value,
        )
        self.assertEqual(
            ("<tool_result>", "write", '{"status":"error","error":"workspace is read-only"}', "</tool_result>"),
            stream.values()[-4:],
        )

    def test_missing_arguments_reject_call(self):
        stream = TokenStream()
        stream.append_turn(
            "assistant",
            '<tool_call> add {"left":2} </tool_call>',
        )

        with self.assertRaises(ToolCallError):
            self.registry.dispatch(stream)

    def test_unknown_tool_rejects_call(self):
        stream = TokenStream()
        stream.append_turn(
            "assistant",
            '<tool_call> delete_everything {} </tool_call>',
        )

        with self.assertRaises(ToolCallError):
            self.registry.dispatch(stream)

    def test_malformed_json_rejects_call(self):
        stream = TokenStream()
        stream.append_turn(
            "assistant",
            "<tool_call> add {not-json} </tool_call>",
        )

        with self.assertRaises(ToolCallError):
            self.registry.dispatch(stream)


if __name__ == "__main__":
    unittest.main()
