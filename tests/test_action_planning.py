import copy
import json
import unittest
from pathlib import Path

from symbolic_sequence import ActionPlanner


class ActionPlannerTests(unittest.TestCase):
    def setUp(self):
        self.planner = ActionPlanner.load_default()

    def test_create_file_goal_selects_the_matching_operation(self):
        plan = self.planner.plan({"kind": "entity_exists", "entity": "file"})

        self.assertEqual("needs_input", plan.status)
        self.assertEqual("create_file", plan.tool_name)
        self.assertEqual({"content": ""}, plan.arguments)
        self.assertEqual(("path",), plan.missing_arguments)
        self.assertFalse(plan.requires_confirmation)

    def test_grounded_goal_argument_is_mapped_without_tool_specific_logic(self):
        goal = {
            "kind": "entity_exists",
            "entity": "file",
            "path": "hello.txt",
        }

        plan = self.planner.plan(goal)

        self.assertEqual("ready", plan.status)
        self.assertEqual("create_file", plan.tool_name)
        self.assertEqual({"path": "hello.txt", "content": ""}, plan.arguments)
        self.assertEqual((), plan.missing_arguments)
        self.assertFalse(plan.requires_confirmation)

    def test_command_goal_selects_run_command_instead_of_file_creation(self):
        goal = {
            "kind": "command_completed",
            "command": "python -m unittest",
        }

        plan = self.planner.plan(goal)

        self.assertEqual("awaiting_confirmation", plan.status)
        self.assertEqual("run_command", plan.tool_name)
        self.assertEqual({"command": "python -m unittest"}, plan.arguments)

    def test_ambiguous_capabilities_are_not_arbitrarily_selected(self):
        path = Path(__file__).resolve().parents[1] / "symbolic_sequence" / "tool_catalog.json"
        with path.open("r", encoding="utf-8") as file:
            catalog = json.load(file)
        tools = catalog["tools"]
        alternate = copy.deepcopy(tools[0])
        alternate["name"] = "another_file_creator"
        planner = ActionPlanner([*tools, alternate])

        plan = planner.plan({"kind": "entity_exists", "entity": "file"})

        self.assertEqual("ambiguous", plan.status)
        self.assertCountEqual(
            ("create_file", "another_file_creator"),
            plan.candidate_tools,
        )
        self.assertIsNone(plan.tool_name)

    def test_unmatched_goal_does_not_fall_back_to_a_generic_command(self):
        plan = self.planner.plan({"kind": "network_resource_available"})

        self.assertEqual("no_matching_tool", plan.status)
        self.assertIsNone(plan.tool_name)

    def test_invalid_tool_argument_type_is_reported(self):
        goal = {
            "kind": "command_completed",
            "command": 42,
        }

        plan = self.planner.plan(goal)

        self.assertEqual("invalid_arguments", plan.status)
        self.assertEqual(("command",), plan.invalid_arguments)
        self.assertEqual({}, plan.arguments)


if __name__ == "__main__":
    unittest.main()
