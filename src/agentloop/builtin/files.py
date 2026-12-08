"""Sandboxed file reader: only files under a fixed root directory can be read."""

from __future__ import annotations

from pathlib import Path

from agentloop.tools import Tool, tool


def resolve_in_root(root: Path, relative: str) -> Path:
    """Resolve ``relative`` under ``root``, refusing anything that escapes it (symlinks too)."""
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"path '{relative}' is outside the sandbox")
    return path


def file_reader(root: str | Path, *, max_chars: int = 20_000) -> Tool:
    """Build a tool that reads UTF-8 text files below ``root`` and nothing else."""
    base = Path(root).resolve()

    @tool(name="read_file")
    def read_file(path: str) -> str:
        """Read a text file from the sandbox directory.

        Args:
            path: File path relative to the sandbox root.
        """
        target = resolve_in_root(base, path)
        if not target.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        if len(text) > max_chars:
            return text[:max_chars] + f"\n[truncated: {len(text) - max_chars} more characters]"
        return text

    return read_file
