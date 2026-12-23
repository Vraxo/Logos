import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from symbolic_sequence import Atom, SymbolicConversationModel
from symbolic_sequence.tool_execution import finish_tool_sequence
from workspace_tools import register_workspace_tools


class WorkspaceToolTests(unittest.TestCase):
    def _run_create_file(self, model, path, content=""):
        model.begin_tool_goal(
            Atom("entity_exists", ("file",)),
            {"path": path, "content": content},
        )
        generated = model.generate_response()
        self.assertEqual("complete", generated.status)
        self.assertEqual("tool_call", generated.response_type)
        return model.dispatch_tools()

    def test_creates_a_relative_file_with_requested_content(self):
        with TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)

            results = self._run_create_file(model, "notes/hello.txt", "hello")

            target = Path(workspace) / "notes" / "hello.txt"
            self.assertTrue(target.is_file())
            self.assertEqual("hello", target.read_text(encoding="utf-8"))
            self.assertEqual(
                {"status": "created", "path": "notes/hello.txt"},
                results[0].value,
            )

    def test_rejects_paths_that_escape_the_workspace(self):
        with TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)
            outside = Path(workspace).parent / "outside.txt"

            results = self._run_create_file(model, "../outside.txt")

            self.assertEqual("error", results[0].value["status"])
            self.assertIn("cannot escape the workspace", results[0].value["error"])
            self.assertFalse(outside.exists())

    def test_rejects_absolute_paths(self):
        with TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)

            results = self._run_create_file(model, str(Path(workspace) / "outside.txt"))

            self.assertEqual("error", results[0].value["status"])
            self.assertIn("workspace-relative", results[0].value["error"])

    def test_does_not_overwrite_an_existing_file(self):
        with TemporaryDirectory() as workspace:
            target = Path(workspace) / "existing.txt"
            target.write_text("keep this", encoding="utf-8")
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)

            results = self._run_create_file(model, "existing.txt", "replace this")

            self.assertEqual("error", results[0].value["status"])
            self.assertIn("existing.txt", results[0].value["error"])
            self.assertEqual("keep this", target.read_text(encoding="utf-8"))


    def test_named_directory_request_generates_and_executes_directory_tool(self):
        with TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)
            model.begin_tool_goal(
                Atom("entity_exists", ("directory",)),
                {"path": "project"},
            )
            result = model.generate_response()
            self.assertEqual("complete", result.status)
            self.assertEqual("tool_call", result.response_type)
            self.assertEqual("create_directory", result.tool_name)
            self.assertEqual((), result.missing_arguments)
            executed = model.dispatch_tools()
            self.assertEqual({"status": "created", "path": "project"}, executed[0].value)
            self.assertTrue((Path(workspace) / "project").is_dir())

    def test_natural_language_directory_request_generates_and_executes_tool(self):
        with TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)

            result = model.respond_to("Create a directory named project.")

            self.assertEqual("complete", result.status)
            self.assertEqual("tool_call", result.response_type)
            self.assertEqual("create_directory", result.tool_name)
            self.assertEqual((), result.missing_arguments)
            executed = model.dispatch_tools()
            self.assertEqual({"status": "created", "path": "project"}, executed[0].value)
            self.assertTrue((Path(workspace) / "project").is_dir())

    def test_sequential_actions_use_the_first_tool_result_to_ground_the_second(self):
        with TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)

            result = model.respond_to(
                'Create a directory named project, then create a file named README.md inside it containing "Hello, world!".'
            )
            self.assertEqual("complete", result.status)
            self.assertEqual("tool_call", result.response_type)
            self.assertEqual("create_directory", result.tool_name)

            result = finish_tool_sequence(model, result)

            target = Path(workspace) / "project" / "README.md"
            self.assertEqual("complete", result.status)
            self.assertEqual("tool_result", result.response_type)
            self.assertTrue(target.is_file())
            self.assertEqual("Hello, world!", target.read_text(encoding="utf-8"))
            values = model.stream.values()
            self.assertEqual(2, values.count("<tool_call>"))
            self.assertEqual(2, values.count("<tool_result>"))
            self.assertIn("README.md", result.text)

    def test_three_dependent_actions_use_each_preceding_tool_result(self):
        with TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)

            result = model.respond_to(
                'Create a directory named project, then create a directory named docs inside it, '
                'then create a file named README.md inside it containing "Hello, world!".'
            )
            self.assertEqual("complete", result.status)
            self.assertEqual("tool_call", result.response_type)
            self.assertEqual("create_directory", result.tool_name)

            result = finish_tool_sequence(model, result)

            target = Path(workspace) / "project" / "docs" / "README.md"
            self.assertEqual("complete", result.status)
            self.assertEqual("tool_result", result.response_type)
            self.assertTrue(target.is_file())
            self.assertEqual("Hello, world!", target.read_text(encoding="utf-8"))
            values = model.stream.values()
            self.assertEqual(3, values.count("<tool_call>"))
            self.assertEqual(3, values.count("<tool_result>"))
            self.assertIn("README.md", result.text)

    def test_failed_first_action_stops_sequence_and_reports_the_error(self):
        with TemporaryDirectory() as workspace:
            project = Path(workspace) / "project"
            project.mkdir()
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)

            result = model.respond_to(
                "Create a directory named project, then create a file named README.md inside it."
            )
            result = finish_tool_sequence(model, result)

            self.assertEqual("complete", result.status)
            self.assertEqual("tool_result", result.response_type)
            self.assertIn("Could not create_directory", result.text)
            self.assertIn("already exists", result.text)
            self.assertFalse((project / "README.md").exists())
            values = model.stream.values()
            self.assertEqual(1, values.count("<tool_call>"))
            self.assertEqual(1, values.count("<tool_result>"))

    def test_directory_executor_rejects_paths_outside_workspace(self):
        with TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)
            tool = model.tools._tools["create_directory"]
            with self.assertRaisesRegex(ValueError, "cannot escape the workspace"):
                tool.handler({"path": "../outside"})

    def test_directory_executor_rejects_existing_directories(self):
        with TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)
            (Path(workspace) / "existing").mkdir()
            tool = model.tools._tools["create_directory"]
            with self.assertRaises(FileExistsError):
                tool.handler({"path": "existing"})


if __name__ == "__main__":
    unittest.main()
