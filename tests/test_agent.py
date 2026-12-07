import pytest

from agentloop import (
    Agent,
    MaxStepsError,
    Message,
    ModelError,
    ScriptedModel,
    ToolCall,
    ToolRegistry,
    tool,
)


@tool
def add(a: int, b: int) -> int:
    """Add two numbers.

    Args:
        a: first number
        b: second number
    """
    return a + b


def call(id: str, name: str = "add", **args: int) -> Message:
    return Message.assistant(tool_calls=[ToolCall(id=id, name=name, arguments=args)])


async def test_final_answer_without_tools() -> None:
    result = await Agent(ScriptedModel([Message.assistant("hi")])).run("hello")
    assert result.output == "hi"
    assert result.steps == 1
    assert result.stop_reason == "final_answer"


async def test_tool_round_trip_and_system_prompt() -> None:
    model = ScriptedModel([call("1", a=2, b=3), Message.assistant("5")])
    agent = Agent(model, ToolRegistry([add]), system_prompt="be brief")
    result = await agent.run("2+3?")
    assert [m.role for m in result.messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert result.messages[3].content == "5"
    assert result.steps == 2
    assert model.calls[0][1] is not None and model.calls[0][1][0]["name"] == "add"


async def test_tool_errors_are_fed_back_to_model() -> None:
    model = ScriptedModel([call("1", "missing"), Message.assistant("sorry")])
    result = await Agent(model, ToolRegistry([add])).run("go")
    assert result.output == "sorry"
    assert "missing" in result.messages[2].content


async def test_max_steps_raises_with_history() -> None:
    model = ScriptedModel([call("1", a=1, b=1), call("2", a=1, b=1), Message.assistant("late")])
    with pytest.raises(MaxStepsError) as exc:
        await Agent(model, ToolRegistry([add]), max_steps=2).run("loop")
    assert len(exc.value.messages) == 5
    assert model.remaining == 1


async def test_model_error_propagates() -> None:
    with pytest.raises(ModelError, match="down"):
        await Agent(ScriptedModel([ModelError("down")])).run("x")


async def test_stop_condition() -> None:
    model = ScriptedModel([call("1", a=1, b=2), Message.assistant("never")])
    agent = Agent(model, ToolRegistry([add]), stop_when=lambda s: s.tool_results[0].content == "3")
    result = await agent.run("go")
    assert result.stop_reason == "stop_condition"
    assert model.remaining == 1


def test_invalid_max_steps() -> None:
    with pytest.raises(ValueError):
        Agent(ScriptedModel(), max_steps=0)
