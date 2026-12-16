import json

import pytest

from agentloop import (
    Agent,
    Message,
    PlanExecutor,
    Planner,
    Price,
    ScriptedModel,
    SubAgent,
    Supervisor,
    ToolCall,
    Usage,
)

PRICE = Price(input_per_mtok=1_000_000, output_per_mtok=0)  # 1 per input token


def reply(i: int, o: int, content: str = "", **kwargs: object) -> Message:
    msg = Message.assistant(content, **kwargs)  # type: ignore[arg-type]
    msg.usage = Usage(input_tokens=i, output_tokens=o)
    return msg


async def test_supervisor_rolls_up_sub_agent_usage_and_cost() -> None:
    sub = SubAgent(
        "researcher",
        "Finds facts.",
        Agent(ScriptedModel([reply(10, 5, "facts")]), price=PRICE),
    )
    ask = reply(
        100,
        20,
        tool_calls=[ToolCall(id="1", name="delegate_to_researcher", arguments={"task": "x"})],
    )
    sup = Supervisor(ScriptedModel([ask, reply(130, 10, "done")]), [sub], price=PRICE)
    res = await sup.run("go")
    assert res.usage == Usage(input_tokens=240, output_tokens=35)
    assert res.cost == pytest.approx(240)


async def test_supervisor_without_delegation_keeps_own_usage() -> None:
    sub = SubAgent("w", "Writes.", Agent(ScriptedModel([])))
    sup = Supervisor(ScriptedModel([reply(7, 3, "hi")]), [sub])
    res = await sup.run("go")
    assert res.usage == Usage(input_tokens=7, output_tokens=3)
    assert res.cost is None


async def test_plan_result_sums_planner_and_step_usage() -> None:
    plan = reply(10, 5, json.dumps({"steps": ["a", "b"]}))
    agent_model = ScriptedModel([reply(3, 1, "one"), reply(4, 2, "two")])
    executor = PlanExecutor(Planner(ScriptedModel([plan])), Agent(agent_model, price=PRICE))
    res = await executor.run("goal")
    assert res.usage == Usage(input_tokens=17, output_tokens=8)
    assert res.cost == pytest.approx(7)
