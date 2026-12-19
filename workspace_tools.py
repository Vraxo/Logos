"""Safe workspace-scoped executors for the symbolic conversation model."""

from __future__ import annotations

from pathlib import Path

from symbolic_sequence import Atom, SymbolicConversationModel


def register_workspace_tools(
    model: SymbolicConversationModel,
    workspace: Path | str | None = None,
) -> None:
    """Register file operations constrained to one explicit workspace root."""
    root = Path.cwd() if workspace is None else Path(workspace)
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()

    def create_file(arguments: dict[str, object]) -> dict[str, str]:
        raw_path = arguments.get("path")
        content = arguments.get("content", "")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("A file path must be a non-empty string.")
        if not isinstance(content, str):
            raise ValueError("File content must be a string.")

        relative_path = Path(raw_path)
        if relative_path.is_absolute():
            raise ValueError("File paths must be workspace-relative.")
        target = (root / relative_path).resolve()
        try:
            target.relative_to(root)
        except ValueError as error:
            raise ValueError("File paths cannot escape the workspace.") from error

        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8", newline="") as file:
            file.write(content)

        return {"status": "created", "path": relative_path.as_posix()}

    def create_directory(arguments: dict[str, object]) -> dict[str, str]:
        raw_path = arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("A directory path must be a non-empty string.")

        relative_path = Path(raw_path)
        if relative_path.is_absolute():
            raise ValueError("Directory paths must be workspace-relative.")
        target = (root / relative_path).resolve()
        try:
            target.relative_to(root)
        except ValueError as error:
            raise ValueError("Directory paths cannot escape the workspace.") from error

        target.mkdir(parents=True, exist_ok=False)
        return {"status": "created", "path": relative_path.as_posix()}

    model.register_tool(
        "create_directory",
        create_directory,
        required_fields=("path",),
        allowed_fields=("path",),
        effects=(Atom("entity_exists", ("directory",)),),
        requires_confirmation=False,
    )

    model.register_tool(
        "create_file",
        create_file,
        required_fields=("path",),
        allowed_fields=("path", "content"),
        effects=(Atom("entity_exists", ("file",)),),
        defaults={"content": ""},
        requires_confirmation=False,
    )
