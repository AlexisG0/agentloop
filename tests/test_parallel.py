import asyncio

import pytest

from agentloop import (
    Agent,
    InMemoryExporter,
    Message,
    ScriptedModel,
    Tool,
    ToolCall,
    ToolRegistry,
    Tracer,
    tool,
)


def calls(n: int) -> Message:
    return Message.assistant(
        tool_calls=[ToolCall(id=str(i), name="work", arguments={"n": i}) for i in range(n)]
    )


def make_tool(running: list[int], peak: list[int], gate: asyncio.Event | None = None) -> Tool:
    @tool
    async def work(n: int) -> str:
        """Do some work.

        Args:
            n: job number
        """
        running.append(n)
        peak.append(len(running))
        if gate is not None:
            if len(running) >= 3:
                gate.set()
            # Times out if the calls were run one after the other.
            await asyncio.wait_for(gate.wait(), timeout=2)
        await asyncio.sleep(0)
        running.remove(n)
        return f"done {n}"

    return work


async def test_calls_overlap_and_keep_order() -> None:
    running: list[int] = []
    peak: list[int] = []
    work = make_tool(running, peak, asyncio.Event())
    model = ScriptedModel([calls(3), Message.assistant("ok")])
    result = await Agent(model, ToolRegistry([work])).run("go")
    assert max(peak) == 3
    assert [m.content for m in result.messages[2:5]] == ["done 0", "done 1", "done 2"]


async def test_concurrency_limit() -> None:
    running: list[int] = []
    peak: list[int] = []
    work = make_tool(running, peak)
    model = ScriptedModel([calls(5), Message.assistant("ok")])
    await Agent(model, ToolRegistry([work]), max_concurrency=2).run("go")
    assert max(peak) == 2


def test_invalid_concurrency() -> None:
    with pytest.raises(ValueError):
        Agent(ScriptedModel(), max_concurrency=0)


async def test_tool_spans_share_step_parent_and_errors_are_isolated() -> None:
    @tool
    async def work(n: int) -> str:
        """Do some work.

        Args:
            n: job number
        """
        if n == 1:
            raise RuntimeError("boom")
        return "fine"

    exporter = InMemoryExporter()
    model = ScriptedModel([calls(3), Message.assistant("ok")])
    result = await Agent(model, ToolRegistry([work]), tracer=Tracer([exporter])).run("go")
    assert [m.content.startswith("Tool") for m in result.messages[2:5]] == [False, True, False]
    tool_spans = [s for s in exporter.spans if s.kind == "tool"]
    step = next(s for s in exporter.spans if s.kind == "step")
    assert {s.parent_id for s in tool_spans} == {step.id}
    assert sorted(s.status for s in tool_spans) == ["error", "ok", "ok"]


async def test_approvals_are_asked_one_at_a_time() -> None:
    active = 0
    overlap = 0

    @tool(requires_approval=True)
    async def work(n: int) -> str:
        """Do some work.

        Args:
            n: job number
        """
        return "x"

    async def approve(call: ToolCall) -> bool:
        nonlocal active, overlap
        active += 1
        overlap = max(overlap, active)
        await asyncio.sleep(0.01)
        active -= 1
        return True

    model = ScriptedModel([calls(3), Message.assistant("ok")])
    await Agent(model, ToolRegistry([work]), approve=approve).run("go")
    assert overlap == 1


async def test_tool_timeout_reports_error_and_run_continues() -> None:
    @tool
    async def hang() -> str:
        """Never finishes in time."""
        await asyncio.sleep(10)
        return "late"

    model = ScriptedModel(
        [
            Message.assistant(tool_calls=[ToolCall(id="1", name="hang", arguments={})]),
            Message.assistant("gave up"),
        ]
    )
    agent = Agent(model, ToolRegistry([hang]), tool_timeout=0.05)
    result = await agent.run("go")
    assert result.output == "gave up"
    tool_msg = next(m for m in result.messages if m.role == "tool")
    assert "timed out" in tool_msg.content


def test_invalid_tool_timeout() -> None:
    with pytest.raises(ValueError):
        Agent(ScriptedModel([]), tool_timeout=0)
