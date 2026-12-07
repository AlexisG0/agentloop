import pytest

from agentloop import Message, ToolCall, ToolError, ToolRegistry, tool


@tool
def add(a: int, b: int = 1) -> int:
    """Add two integers.

    Args:
        a: The first number.
        b: The second number,
            defaults to one.
    """
    return a + b


@tool(name="shout")
async def _shout(text: str) -> str:
    """Upper-case text."""
    return text.upper()


def test_schema_from_hints_and_docstring() -> None:
    spec = add.spec()
    assert spec["name"] == "add"
    assert spec["description"] == "Add two integers."
    params = spec["parameters"]
    assert params["required"] == ["a"]
    assert params["properties"]["a"] == {"type": "integer", "description": "The first number."}
    assert params["properties"]["b"]["default"] == 1
    assert params["properties"]["b"]["description"] == "The second number, defaults to one."
    assert params["additionalProperties"] is False


def test_missing_type_hint_rejected() -> None:
    def bad(x):  # type: ignore[no-untyped-def]
        return x

    with pytest.raises(ToolError):
        tool(bad)


async def test_execute_sync_and_async() -> None:
    reg = ToolRegistry([add, _shout])
    r = await reg.execute(ToolCall(id="1", name="add", arguments={"a": 2, "b": 3}))
    assert (r.content, r.is_error) == ("5", False)
    r = await reg.execute(ToolCall(id="2", name="shout", arguments={"text": "hi"}))
    assert r.content == "HI"
    assert r.to_message() == Message.tool("2", "HI")


async def test_errors_become_results() -> None:
    @tool
    def boom() -> str:
        raise RuntimeError("nope")

    reg = ToolRegistry([add, boom])
    unknown = await reg.execute(ToolCall(id="1", name="zzz"))
    assert unknown.is_error and "Available tools: add, boom" in unknown.content
    bad = await reg.execute(ToolCall(id="2", name="add", arguments={"a": "x"}))
    assert bad.is_error and "a:" in bad.content
    extra = await reg.execute(ToolCall(id="3", name="add", arguments={"a": 1, "c": 2}))
    assert extra.is_error
    failed = await reg.execute(ToolCall(id="4", name="boom"))
    assert failed.is_error and "RuntimeError: nope" in failed.content


def test_duplicate_registration() -> None:
    reg = ToolRegistry([add])
    with pytest.raises(ToolError):
        reg.register(add)
    assert "add" in reg and len(reg) == 1
