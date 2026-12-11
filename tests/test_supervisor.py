import pytest

from agentloop import (
    Agent,
    InMemoryExporter,
    Message,
    ScriptedModel,
    SubAgent,
    Supervisor,
    ToolCall,
    Tracer,
)


def call(name: str, task: str) -> Message:
    return Message.assistant(tool_calls=[ToolCall(id="1", name=name, arguments={"task": task})])


def team(
    sup_script: list[Message], *, writer_script: list[Message] | None = None
) -> tuple[Supervisor, ScriptedModel, ScriptedModel, InMemoryExporter]:
    exporter = InMemoryExporter()
    researcher_model = ScriptedModel([Message.assistant("facts: 42")])
    writer_model = ScriptedModel(writer_script or [Message.assistant("draft")])
    subs = [
        SubAgent("researcher", "Finds facts.", Agent(researcher_model)),
        SubAgent("writer", "Writes prose.", Agent(writer_model, max_steps=1)),
    ]
    sup_model = ScriptedModel(sup_script)
    sup = Supervisor(sup_model, subs, tracer=Tracer([exporter]))
    return sup, sup_model, researcher_model, exporter


async def test_delegates_and_returns_final_answer() -> None:
    sup, sup_model, researcher, _ = team(
        [call("delegate_to_researcher", "find the answer"), Message.assistant("It is 42.")]
    )
    res = await sup.run("What is the answer?")
    assert res.output == "It is 42."
    assert researcher.calls[0][0][-1].content == "find the answer"
    assert sup_model.calls[1][0][-1].content == "facts: 42"


async def test_specs_expose_name_and_description() -> None:
    sup, sup_model, _, _ = team([Message.assistant("done")])
    await sup.run("hi")
    specs = {s["name"]: s for s in sup_model.calls[0][1] or []}
    assert specs["delegate_to_writer"]["description"] == "Writes prose."
    assert "task" in specs["delegate_to_writer"]["parameters"]["properties"]


async def test_sub_agent_failure_becomes_tool_error() -> None:
    loop = Message.assistant(tool_calls=[ToolCall(id="x", name="nope", arguments={})])
    sup, sup_model, _, _ = team(
        [call("delegate_to_writer", "write"), Message.assistant("gave up")],
        writer_script=[loop],
    )
    res = await sup.run("go")
    assert res.output == "gave up"
    assert "writer failed" in sup_model.calls[1][0][-1].content


async def test_sub_agent_spans_nest_under_supervisor_run() -> None:
    sup, _, _, exporter = team([call("delegate_to_researcher", "q"), Message.assistant("ok")])
    await sup.run("go")
    runs = [s for s in exporter.spans if s.kind == "run"]
    assert len(runs) == 2
    root = next(s for s in runs if s.parent_id is None)
    inner = next(s for s in runs if s.parent_id is not None)
    assert inner.trace_id == root.trace_id
    parent = next(s for s in exporter.spans if s.id == inner.parent_id)
    assert parent.kind == "tool" and parent.name == "delegate_to_researcher"


def test_requires_sub_agents() -> None:
    with pytest.raises(ValueError):
        Supervisor(ScriptedModel([]), [])
