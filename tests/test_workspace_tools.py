import tempfile
import unittest
from pathlib import Path

from symbolic_sequence import SymbolicConversationModel
from workspace_tools import register_workspace_tools


class WorkspaceToolTests(unittest.TestCase):
    def test_named_directory_request_generates_and_executes_directory_tool(self):
        with tempfile.TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)

            result = model.respond_to("Create a directory named project.")

            self.assertEqual("complete", result.status)
            self.assertEqual("tool_call", result.response_type)
            self.assertEqual("create_directory", result.tool_name)
            self.assertEqual((), result.missing_arguments)

            executed = model.dispatch_tools()

            self.assertEqual(
                ({"status": "created", "path": "project"},),
                tuple(item.value for item in executed),
            )
            self.assertTrue((Path(workspace) / "project").is_dir())

    def test_directory_executor_rejects_paths_outside_workspace(self):
        with tempfile.TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)
            tool = model.tools._tools["create_directory"]

            with self.assertRaisesRegex(ValueError, "cannot escape the workspace"):
                tool.handler({"path": "../outside"})

    def test_directory_executor_rejects_existing_directories(self):
        with tempfile.TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)
            (Path(workspace) / "existing").mkdir()
            tool = model.tools._tools["create_directory"]

            with self.assertRaises(FileExistsError):
                tool.handler({"path": "existing"})


    def test_named_directory_request_generates_and_executes_directory_tool(self):
        with tempfile.TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)

            result = model.respond_to("Create a directory named project.")

            self.assertEqual("complete", result.status)
            self.assertEqual("tool_call", result.response_type)
            self.assertEqual("create_directory", result.tool_name)
            self.assertEqual((), result.missing_arguments)

            executed = model.dispatch_tools()

            self.assertEqual(
                {"status": "created", "path": "project"},
                executed[0].value,
            )
            self.assertTrue((Path(workspace) / "project").is_dir())

    def test_directory_executor_rejects_paths_outside_workspace(self):
        with tempfile.TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)
            tool = model.tools._tools["create_directory"]

            with self.assertRaisesRegex(ValueError, "workspace-relative"):
                tool.handler({"path": "../outside"})

    def test_directory_executor_rejects_existing_directories(self):
        with tempfile.TemporaryDirectory() as workspace:
            model = SymbolicConversationModel()
            register_workspace_tools(model, workspace)
            (Path(workspace) / "existing").mkdir()
            tool = model.tools._tools["create_directory"]

            with self.assertRaises(FileExistsError):
                tool.handler({"path": "existing"})


if __name__ == "__main__":
    unittest.main()
