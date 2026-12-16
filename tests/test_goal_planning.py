import json
import unittest

from benchmark import run_case
from chat import run_chat
from symbolic_sequence import DialoguePlanner, SymbolicConversationModel, SymbolicLanguageContinuation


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

    def test_repl_does_not_select_a_tool_outside_token_generation(self):
        remaining = iter(["Create a file.", ":quit"])
        output = []

        run_chat(lambda _: next(remaining), output.append)

        self.assertIn("What path should I use?", output)
        self.assertFalse(any("Operation selected:" in line for line in output))
        self.assertFalse(any("create_file" in line for line in output))
        self.assertNotIn("File created.", output)

    def test_goal_benchmark_records_the_actual_user_facing_response(self):
        result = run_case({"mode": "goal", "input": "Create a file."})

        self.assertEqual(["What path should I use?"], result)

    def test_create_file_response_is_generated_by_the_shared_token_kernel(self):
        model = SymbolicConversationModel()

        result = model.respond_to("Create a file.")

        self.assertEqual("complete", result.status)
        self.assertEqual("clarification", result.response_type)
        self.assertEqual("What path should I use?", result.text)
        self.assertEqual(("path",), result.missing_arguments)
        self.assertEqual("create_file", result.tool_name)
        self.assertEqual(
            ("<assistant>", "What", "path", "should", "I", "use", "?", "</turn>"),
            tuple(token.value for token in result.generated_tokens),
        )
        self.assertNotIn("<tool_call>", model.stream.values())


if __name__ == "__main__":
    unittest.main()
