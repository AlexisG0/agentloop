import json

import pytest

from agentloop import (
    Agent,
    InMemoryExporter,
    Message,
    ModelError,
    PlanError,
    PlanExecutor,
    Planner,
    ScriptedModel,
    Tracer,
)
from agentloop.messages import ToolCall


def plan_msg(*steps: str) -> Message:
    return Message.assistant(json.dumps({"steps": list(steps)}))


def tool_loop() -> Message:
    """A reply that asks for a tool forever, so a 1-step agent hits max_steps."""
    return Message.assistant("", tool_calls=[ToolCall(id="1", name="nope", arguments={})])


def make(
    planner_script: list[Message], agent_script: list[Message | Exception], max_replans: int = 2
) -> tuple[PlanExecutor, ScriptedModel, ScriptedModel, InMemoryExporter]:
    planner_model = ScriptedModel(planner_script)
    agent_model = ScriptedModel(agent_script)
    exporter = InMemoryExporter()
    agent = Agent(agent_model, max_steps=1, tracer=Tracer([exporter]))
    executor = PlanExecutor(Planner(planner_model), agent, max_replans=max_replans)
    return executor, planner_model, agent_model, exporter


async def test_runs_all_steps_in_order() -> None:
    ex, _, agent_model, _ = make(
        [plan_msg("find", "summarise")],
        [Message.assistant("found it"), Message.assistant("summary")],
    )
    res = await ex.run("goal")
    assert [o.status for o in res.outcomes] == ["done", "done"]
    assert res.output == "summary" and res.replans == 0
    second_prompt = agent_model.calls[1][0][-1].content
    assert "find: found it" in second_prompt and "Current step: summarise" in second_prompt


async def test_replans_after_failed_step() -> None:
    ex, planner_model, _, exporter = make(
        [plan_msg("bad step"), plan_msg("good step")],
        [tool_loop(), Message.assistant("ok")],
    )
    res = await ex.run("goal")
    assert res.replans == 1
    assert [o.status for o in res.outcomes] == ["failed", "done"]
    assert "[failed] bad step" in planner_model.calls[1][0][-1].content
    kinds = [s.kind for s in exporter.spans]
    assert "plan" in kinds and kinds.count("plan_step") == 2


async def test_gives_up_after_max_replans() -> None:
    ex, _, _, _ = make([plan_msg("a"), plan_msg("b")], [tool_loop(), tool_loop()], max_replans=1)
    with pytest.raises(PlanError) as info:
        await ex.run("goal")
    assert len(info.value.outcomes) == 2


async def test_model_errors_propagate() -> None:
    ex, _, _, _ = make([plan_msg("a")], [ModelError("down")])
    with pytest.raises(ModelError):
        await ex.run("goal")
