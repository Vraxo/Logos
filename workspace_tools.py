"""Safe workspace-scoped executors for the symbolic conversation model."""

from __future__ import annotations

from pathlib import Path

from symbolic_sequence import Atom, SymbolicConversationModel


def register_workspace_tools(
    model: SymbolicConversationModel,
    workspace: Path | str | None = None,
) -> None:
    """Register creation and inspection operations constrained to one workspace root."""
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

    def resolve_workspace_path(raw_path: object, description: str) -> tuple[Path, str]:
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"A {description} path must be a non-empty string.")

        relative_path = Path(raw_path)
        if relative_path.is_absolute():
            raise ValueError(f"{description.capitalize()} paths must be workspace-relative.")
        target = (root / relative_path).resolve()
        try:
            target.relative_to(root)
        except ValueError as error:
            raise ValueError(f"{description.capitalize()} paths cannot escape the workspace.") from error
        return target, relative_path.as_posix()

    def list_directory(arguments: dict[str, object]) -> dict[str, object]:
        target, relative_path = resolve_workspace_path(arguments.get("path"), "directory")
        if not target.is_dir():
            raise NotADirectoryError(f"Directory does not exist: {relative_path}")

        entries = [
            {
                "name": entry.name,
                "type": "directory" if entry.is_dir() else "file",
            }
            for entry in sorted(target.iterdir(), key=lambda item: item.name.casefold())
        ]
        return {"status": "listed", "path": relative_path, "entries": entries}

    def read_file(arguments: dict[str, object]) -> dict[str, str]:
        target, relative_path = resolve_workspace_path(arguments.get("path"), "file")
        if not target.is_file():
            raise FileNotFoundError(f"File does not exist: {relative_path}")
        if target.stat().st_size > 1_000_000:
            raise ValueError("Files larger than 1 MB cannot be read.")

        return {
            "status": "read",
            "path": relative_path,
            "content": target.read_text(encoding="utf-8"),
        }

    model.register_tool(
        "list_directory",
        list_directory,
        required_fields=("path",),
        allowed_fields=("path",),
        effects=(Atom("directory_listed", ("directory",)),),
        requires_confirmation=False,
    )

    model.register_tool(
        "read_file",
        read_file,
        required_fields=("path",),
        allowed_fields=("path",),
        effects=(Atom("file_read", ("file",)),),
        requires_confirmation=False,
    )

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
