import pytest

from agentloop import (
    Agent,
    InMemoryExporter,
    Message,
    Price,
    ScriptedModel,
    ToolCall,
    ToolRegistry,
    Tracer,
    Usage,
    tool,
)


@tool
def ping() -> str:
    """Return pong."""
    return "pong"


def reply(usage: Usage | None, **kwargs: object) -> Message:
    msg = Message.assistant(**kwargs)  # type: ignore[arg-type]
    msg.usage = usage
    return msg


def test_usage_arithmetic() -> None:
    a = Usage(input_tokens=2, output_tokens=3)
    b = Usage(input_tokens=5, output_tokens=7)
    assert (a + b) == Usage(input_tokens=7, output_tokens=10)
    assert (a + b).total_tokens == 17
    assert Usage.sum([]) == Usage()


def test_negative_tokens_rejected() -> None:
    with pytest.raises(ValueError):
        Usage(input_tokens=-1)


def test_price_cost() -> None:
    price = Price(input_per_mtok=3, output_per_mtok=15)
    assert price.cost(Usage(input_tokens=1_000_000, output_tokens=100_000)) == pytest.approx(4.5)


async def test_run_aggregates_usage_over_steps() -> None:
    call = ToolCall(id="1", name="ping")
    model = ScriptedModel(
        [
            reply(Usage(input_tokens=100, output_tokens=10), tool_calls=[call]),
            reply(Usage(input_tokens=130, output_tokens=20), content="done"),
        ]
    )
    result = await Agent(model, ToolRegistry([ping])).run("go")
    assert result.usage == Usage(input_tokens=230, output_tokens=30)
    assert result.cost is None


async def test_cost_uses_price() -> None:
    model = ScriptedModel([reply(Usage(input_tokens=1_000, output_tokens=500), content="ok")])
    agent = Agent(model, price=Price(input_per_mtok=3, output_per_mtok=15))
    result = await agent.run("hi")
    assert result.cost == pytest.approx(0.0105)


async def test_missing_usage_counts_as_zero() -> None:
    result = await Agent(ScriptedModel([Message.assistant("ok")])).run("hi")
    assert result.usage == Usage()


async def test_usage_is_traced() -> None:
    exporter = InMemoryExporter()
    model = ScriptedModel([reply(Usage(input_tokens=4, output_tokens=2), content="ok")])
    agent = Agent(
        model, tracer=Tracer([exporter]), price=Price(input_per_mtok=1, output_per_mtok=1)
    )
    await agent.run("hi")
    run = next(s for s in exporter.spans if s.kind == "run")
    assert run.attributes["input_tokens"] == 4
    assert run.attributes["output_tokens"] == 2
    assert run.attributes["cost"] == pytest.approx(6e-6)
