"""Research assistant: searches a folder of notes, reads the best match, answers with a source.

Run: ``uv run python examples/research_assistant.py "How should I handle retries?"``
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from _common import model_from_env

from agentloop import Agent, Message, ModelClient, ToolCall, ToolRegistry, tool
from agentloop.builtin import file_reader

NOTES = Path(__file__).parent / "data" / "notes"
SYSTEM = "You answer questions from the user's notes. Search first, read the file, cite it."


def build_agent(model: ModelClient, notes: Path = NOTES) -> Agent:
    """Wire the model to a note search tool and the sandboxed file reader."""

    @tool
    def search_notes(query: str) -> str:
        """List note files containing every word of the query.

        Args:
            query: Words to look for, case-insensitive.
        """
        words = query.lower().split()
        hits = [
            p.name
            for p in sorted(notes.glob("*.md"))
            if all(w in p.read_text(encoding="utf-8").lower() for w in words)
        ]
        return "\n".join(hits) or "no matching notes"

    return Agent(
        model, ToolRegistry([search_notes, file_reader(notes)]), system_prompt=SYSTEM, max_steps=6
    )


def demo_script() -> list[Message]:
    """The scripted conversation used when no real model is configured."""
    return [
        Message.assistant(
            tool_calls=[ToolCall(id="1", name="search_notes", arguments={"query": "retry"})]
        ),
        Message.assistant(
            tool_calls=[ToolCall(id="2", name="read_file", arguments={"path": "retries.md"})]
        ),
        Message.assistant("Retry transient errors with backoff and jitter (source: retries.md)."),
    ]


async def main(question: str) -> str:
    """Answer ``question`` and return the final text."""
    result = await build_agent(model_from_env(demo_script())).run(question)
    return result.output


if __name__ == "__main__":
    print(asyncio.run(main(" ".join(sys.argv[1:]) or "How should I handle retries?")))
