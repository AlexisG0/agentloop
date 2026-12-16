"""File organizer: sorts a folder into sub-folders by file type, asking before every move.

Run: ``uv run python examples/file_organizer.py some/folder`` (it prompts for each move).
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

from _common import model_from_env

from agentloop import Agent, Message, ModelClient, ToolCall, ToolRegistry, tool
from agentloop.agent import Approver
from agentloop.builtin.files import resolve_in_root

SYSTEM = "You tidy a folder. List it, then move each file into a folder named after its type."


def organizer_tools(root: Path) -> ToolRegistry:
    """List and move tools confined to ``root``. Moves require approval."""
    base = root.resolve()

    @tool
    def list_files() -> str:
        """List every file below the folder, one relative path per line."""
        paths = sorted(p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file())
        return "\n".join(paths) or "empty folder"

    @tool(requires_approval=True)
    def move_file(source: str, destination: str) -> str:
        """Move a file inside the folder, creating parent folders as needed.

        Args:
            source: Current relative path.
            destination: New relative path.
        """
        src = resolve_in_root(base, source)
        dst = resolve_in_root(base, destination)
        if not src.is_file():
            raise FileNotFoundError(f"no such file: {source}")
        if dst.exists():
            raise FileExistsError(f"destination exists: {destination}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
        return f"moved {source} -> {destination}"

    return ToolRegistry([list_files, move_file])


def build_agent(model: ModelClient, root: Path, approve: Approver) -> Agent:
    """Wire the model to the organizer tools with a human approval callback."""
    return Agent(model, organizer_tools(root), system_prompt=SYSTEM, approve=approve, max_steps=10)


def demo_script() -> list[Message]:
    """The scripted conversation used when no real model is configured."""
    moves = [("report.txt", "text/report.txt"), ("photo.png", "images/photo.png")]
    return [
        Message.assistant(tool_calls=[ToolCall(id="1", name="list_files")]),
        Message.assistant(
            tool_calls=[
                ToolCall(id=f"m{i}", name="move_file", arguments={"source": s, "destination": d})
                for i, (s, d) in enumerate(moves)
            ]
        ),
        Message.assistant("Sorted 2 files into text/ and images/."),
    ]


async def ask_on_terminal(call: ToolCall) -> bool:
    """Approver that asks the user on stdin."""
    answer = await asyncio.to_thread(input, f"allow {call.name}({call.arguments})? [y/N] ")
    return answer.strip().lower() == "y"


async def main(folder: str | None = None, approve: Approver = ask_on_terminal) -> str:
    """Organise ``folder`` (a throwaway demo folder if omitted) and return the summary."""
    if folder is None:
        root = Path(tempfile.mkdtemp(prefix="agentloop-organizer-"))
        (root / "report.txt").write_text("quarterly numbers")
        (root / "photo.png").write_bytes(b"\x89PNG")
    else:
        root = Path(folder)
    result = await build_agent(model_from_env(demo_script()), root, approve).run("Organize it")
    return result.output


if __name__ == "__main__":
    print(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else None)))
