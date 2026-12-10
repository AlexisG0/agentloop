import io
from collections.abc import Callable
from pathlib import Path

import pytest
from rich.console import Console

from agentloop import (
    Agent,
    ConsoleExporter,
    InMemoryExporter,
    JsonlExporter,
    MaxStepsError,
    Message,
    ScriptedModel,
    ToolCall,
    ToolRegistry,
    Tracer,
    read_jsonl,
    tool,
)


@tool
def boom() -> str:
    """Always fails."""
    raise RuntimeError("nope")


def ticking() -> Callable[[], float]:
    ticks = iter(range(1000))
    return lambda: float(next(ticks))


def call(name: str) -> Message:
    return Message.assistant(tool_calls=[ToolCall(id="1", name=name)])


async def test_agent_emits_nested_spans() -> None:
    exp = InMemoryExporter()
    model = ScriptedModel([call("boom"), Message.assistant("done")])
    agent = Agent(model, ToolRegistry([boom]), tracer=Tracer([exp], clock=ticking()))
    await agent.run("go")

    runs = [s for s in exp.spans if s.kind == "run"]
    steps = [s for s in exp.spans if s.kind == "step"]
    tools = [s for s in exp.spans if s.kind == "tool"]
    assert len(runs) == 1 and len(steps) == 2 and len(tools) == 1
    run = runs[0]
    assert run.parent_id is None and run.attributes["steps"] == 2
    assert all(s.trace_id == run.trace_id for s in exp.spans)
    assert tools[0].status == "error" and "nope" in (tools[0].error or "")
    first_step = next(s for s in steps if s.attributes["step"] == 1)
    assert tools[0].parent_id == first_step.id
    assert run.duration is not None and run.duration > 0


async def test_exception_marks_run_span() -> None:
    exp = InMemoryExporter()
    model = ScriptedModel([call("boom")] * 2)
    agent = Agent(model, ToolRegistry([boom]), max_steps=2, tracer=Tracer([exp]))
    with pytest.raises(MaxStepsError):
        await agent.run("go")
    run = next(s for s in exp.spans if s.kind == "run")
    assert run.status == "error" and "MaxStepsError" in (run.error or "")


async def test_separate_runs_get_separate_traces() -> None:
    exp = InMemoryExporter()
    agent = Agent(
        ScriptedModel([Message.assistant("a"), Message.assistant("b")]), tracer=Tracer([exp])
    )
    await agent.run("1")
    await agent.run("2")
    assert len({s.trace_id for s in exp.spans}) == 2


async def test_jsonl_roundtrip_and_console(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    buf = io.StringIO()
    tracer = Tracer([JsonlExporter(path), ConsoleExporter(Console(file=buf, width=100))])
    await Agent(ScriptedModel([Message.assistant("hi")]), tracer=tracer).run("yo")
    spans = read_jsonl(path)
    assert [s.kind for s in spans] == ["model", "step", "run"]
    out = buf.getvalue()
    assert "agent.run" in out and "model.complete" in out


async def test_agent_without_tracer_still_works() -> None:
    result = await Agent(ScriptedModel([Message.assistant("hi")])).run("yo")
    assert result.output == "hi"
