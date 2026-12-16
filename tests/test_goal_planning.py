import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark import run_case, run_case_with_trace
from chat import run_chat
from symbolic_sequence import DialoguePlanner, SymbolicConversationModel, SymbolicLanguageContinuation
from workspace_tools import register_workspace_tools


class GoalPlanningTests(unittest.TestCase):
    def test_create_file_request_becomes_a_goal_not_a_factual_claim(self):
        language = SymbolicLanguageContinuation()
        parsed = language.parse_text("Create a file.")

        self.assertEqual("complete", parsed.status)
        self.assertEqual("action_request", parsed.meanings[0]["kind"])
        self.assertEqual("create", parsed.meanings[0]["action"]["lemma"])
        self.assertEqual(
            "file",
            parsed.meanings[0]["action"]["complement"]["object"]["value"],
        )

        plan = DialoguePlanner(language).plan("Create a file.")

        self.assertEqual("goal", plan.response_type)
        self.assertEqual(
            {"kind": "entity_exists", "entity": "file"},
            plan.goal,
        )

    def test_goal_effects_are_selected_from_verb_frame_data(self):
        knowledge = SymbolicLanguageContinuation._load_default_knowledge()
        knowledge["lexicon"].append({
            "word": "archive",
            "category": "Verb",
            "meaning": {"lemma": "archive", "tense": "base"},
            "continuation": False,
        })
        knowledge["verb_frames"].append({
            "verb": "archive",
            "complement_kind": "direct_object",
            "predicate": "archives",
            "answer_template": {
                "kind": "direct_object",
                "object": {
                    "kind": "entity",
                    "value": {"slot": "object"},
                    "definiteness": {"default": "definite"},
                },
            },
            "goal_effect": {
                "kind": "entity_archived",
                "entity": {"slot": "object"},
            },
        })
        language = SymbolicLanguageContinuation(knowledge)
        parsed = language.parse_text("Archive a file.")

        self.assertEqual("complete", parsed.status)
        self.assertEqual(
            {"kind": "entity_archived", "entity": "file"},
            language.goal_effect_for_meaning(parsed.meanings[0]),
        )

    def test_repl_generates_and_executes_a_default_named_file(self):
        remaining = iter(["Create a file.", ":quit"])
        output = []

        with TemporaryDirectory() as workspace:
            run_chat(lambda _: next(remaining), output.append, workspace=workspace)

            created_file = Path(workspace) / "new_file.txt"
            self.assertTrue(created_file.is_file())
            self.assertEqual("", created_file.read_text(encoding="utf-8"))

        self.assertIn("Created new_file.txt.", output)
        self.assertFalse(any("Operation selected:" in line for line in output))
        self.assertFalse(any("What path should I use?" in line for line in output))

    def test_goal_benchmark_records_each_argument_in_the_execution_trace(self):
        case = {"mode": "goal", "input": "Create a file."}
        result = run_case(case)
        outputs, trace = run_case_with_trace(case)

        self.assertEqual(["Created new_file.txt."], result)
        self.assertEqual(result, outputs)
        self.assertEqual(
            [
                ("user", "input", "<user>"),
                ("user", "input", "Create"),
                ("user", "input", "a"),
                ("user", "input", "file"),
                ("user", "input", "."),
                ("user", "input", "</turn>"),
                ("model", "tool_call", "<assistant>"),
                ("model", "tool_call", "<tool_call>"),
                ("model", "tool_call", "create_file"),
                ("model", "tool_call", "<tool_argument>"),
                ("model", "tool_call", "path"),
                ("model", "tool_call", '"new_file.txt"'),
                ("model", "tool_call", "</tool_argument>"),
                ("model", "tool_call", "<tool_argument>"),
                ("model", "tool_call", "content"),
                ("model", "tool_call", '""'),
                ("model", "tool_call", "</tool_argument>"),
                ("model", "tool_call", "</tool_call>"),
                ("model", "tool_call", "</turn>"),
                ("executor", "tool_result", "<tool_result>"),
                ("executor", "tool_result", "create_file"),
                ("executor", "tool_result", '{"status":"created","path":"new_file.txt"}'),
                ("executor", "tool_result", "</tool_result>"),
                ("model", "response", "<assistant>"),
                ("model", "response", "Created"),
                ("model", "response", "new_file.txt"),
                ("model", "response", "."),
                ("model", "response", "</turn>"),
            ],
            [(event["source"], event["phase"], event["token"]) for event in trace],
        )
        self.assertEqual(list(range(28)), [event["index"] for event in trace])

    def test_repl_stream_command_exposes_generated_tool_call_and_result(self):
        remaining = iter(["Create a file.", ":stream", ":quit"])
        output = []

        with TemporaryDirectory() as workspace:
            run_chat(lambda _: next(remaining), output.append, workspace=workspace)

        self.assertIn("0007 <tool_call>", output)
        self.assertIn('0011 "new_file.txt"', output)
        self.assertIn("0014 content", output)
        self.assertIn("0019 <tool_result>", output)
        self.assertIn("0023 <assistant>", output)

    def test_file_name_and_tool_call_are_generated_through_the_shared_kernel(self):
        with TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)

            tool_call = model.respond_to("Create a file.")

            self.assertEqual("complete", tool_call.status)
            self.assertEqual("tool_call", tool_call.response_type)
            self.assertEqual("create_file", tool_call.tool_name)
            self.assertEqual((), tool_call.missing_arguments)
            self.assertIn("<tool_call>", model.stream.values())

            model.dispatch_tools()
            response = model.respond_to_tool_results()

            self.assertEqual("complete", response.status)
            self.assertEqual("Created new_file.txt.", response.text)
            self.assertTrue((Path(workspace) / "new_file.txt").is_file())


if __name__ == "__main__":
    unittest.main()
