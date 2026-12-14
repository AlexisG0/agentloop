import sys
from pathlib import Path

import pytest

from agentloop import (
    Agent,
    MCPError,
    Message,
    ScriptedModel,
    StdioMCPClient,
    ToolCall,
    ToolRegistry,
)

SERVER = [sys.executable, str(Path(__file__).parent / "fake_mcp_server.py")]


async def test_lists_tools_with_server_schema() -> None:
    async with StdioMCPClient(SERVER) as client:
        tools = {t.name: t for t in await client.tools()}
    assert set(tools) == {"add", "boom"}
    spec = tools["add"].spec()
    assert spec["description"] == "Add two integers."
    assert spec["parameters"]["required"] == ["a", "b"]


async def test_call_tool_returns_text() -> None:
    async with StdioMCPClient(SERVER) as client:
        assert await client.call_tool("add", {"a": 2, "b": 3}) == "5"


async def test_server_error_result_becomes_failed_tool_call() -> None:
    async with StdioMCPClient(SERVER) as client:
        registry = ToolRegistry(await client.tools())
        result = await registry.execute(ToolCall(id="1", name="boom", arguments={}))
    assert result.is_error
    assert "kaput" in result.content


async def test_protocol_error_raises() -> None:
    async with StdioMCPClient(SERVER) as client:
        with pytest.raises(MCPError, match="unknown tool"):
            await client.call_tool("nope", {})


async def test_agent_uses_mcp_tools() -> None:
    async with StdioMCPClient(SERVER) as client:
        model = ScriptedModel(
            [
                Message.assistant(
                    tool_calls=[ToolCall(id="1", name="add", arguments={"a": 20, "b": 22})]
                ),
                Message.assistant("The sum is 42."),
            ]
        )
        result = await Agent(model, ToolRegistry(await client.tools())).run("add 20 and 22")
    assert result.output == "The sum is 42."
    assert any(m.role == "tool" and m.content == "42" for m in result.messages)


async def test_missing_executable_raises() -> None:
    with pytest.raises(MCPError, match="cannot start"):
        await StdioMCPClient(["/nonexistent/mcp-server"]).start()


async def test_server_exit_raises() -> None:
    client = StdioMCPClient([sys.executable, "-c", "pass"], timeout=5)
    with pytest.raises(MCPError, match="exited"):
        await client.start()


def test_empty_command_rejected() -> None:
    with pytest.raises(ValueError):
        StdioMCPClient([])
