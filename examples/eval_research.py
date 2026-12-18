"""Scores the research assistant with the evaluation harness.

Run: ``uv run python examples/eval_research.py``

Each task builds a fresh agent on a scripted model, so the report is
deterministic. Point ``build`` at a real model to measure a real one.
"""

from __future__ import annotations

import asyncio

import research_assistant

from agentloop import Agent, EvalReport, EvalSuite, EvalTask, Message, ScriptedModel, ToolCall
from agentloop.evals import called_tool, max_steps, output_contains


def _build_cited() -> Agent:
    return research_assistant.build_agent(ScriptedModel(research_assistant.demo_script()))


def _build_unread() -> Agent:
    """A weaker run that answers without opening the note."""
    script = [
        Message.assistant(
            tool_calls=[ToolCall(id="1", name="search_notes", arguments={"query": "retry"})]
        ),
        Message.assistant("Just retry a few times."),
    ]
    return research_assistant.build_agent(ScriptedModel(script))


def build_suite() -> EvalSuite:
    """One task that should pass and one that should be caught by its checks."""
    return EvalSuite(
        "research-assistant",
        [
            EvalTask(
                "cites the note",
                "How should I handle retries?",
                _build_cited,
                [called_tool("read_file", times=1), output_contains("retries.md"), max_steps(3)],
            ),
            EvalTask(
                "answers without reading",
                "How should I handle retries?",
                _build_unread,
                [called_tool("read_file"), output_contains("retries.md")],
            ),
        ],
    )


async def main() -> EvalReport:
    """Run the suite and return its report."""
    return await build_suite().run()


if __name__ == "__main__":
    print(asyncio.run(main()).render())
