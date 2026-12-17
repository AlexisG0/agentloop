from agentloop import (
    Agent,
    InMemoryExporter,
    Message,
    ScriptedModel,
    ToolCall,
    ToolRegistry,
    Tracer,
    tool,
)

ran: list[str] = []


@tool(requires_approval=True)
def delete_file(path: str) -> str:
    """Delete a file.

    Args:
        path: file to delete
    """
    ran.append(path)
    return f"deleted {path}"


def request() -> Message:
    call = ToolCall(id="1", name="delete_file", arguments={"path": "a.txt"})
    return Message.assistant(tool_calls=[call])


async def test_approved_call_runs() -> None:
    ran.clear()
    seen: list[ToolCall] = []

    async def approve(call: ToolCall) -> bool:
        seen.append(call)
        return True

    model = ScriptedModel([request(), Message.assistant("done")])
    result = await Agent(model, ToolRegistry([delete_file]), approve=approve).run("go")
    assert ran == ["a.txt"]
    assert seen[0].name == "delete_file"
    assert result.messages[2].content == "deleted a.txt"


async def test_denial_is_an_error_result() -> None:
    ran.clear()

    async def approve(call: ToolCall) -> bool:
        return False

    model = ScriptedModel([request(), Message.assistant("ok, skipped")])
    result = await Agent(model, ToolRegistry([delete_file]), approve=approve).run("go")
    assert ran == []
    assert "denied" in result.messages[2].content
    assert result.output == "ok, skipped"


async def test_missing_approver_denies() -> None:
    ran.clear()
    model = ScriptedModel([request(), Message.assistant("ok")])
    result = await Agent(model, ToolRegistry([delete_file])).run("go")
    assert ran == []
    assert "no approver" in result.messages[2].content


async def test_failing_approver_is_an_error_result() -> None:
    ran.clear()

    async def approve(call: ToolCall) -> bool:
        raise EOFError("stdin closed")

    model = ScriptedModel([request(), Message.assistant("ok")])
    result = await Agent(model, ToolRegistry([delete_file]), approve=approve).run("go")
    assert ran == []
    content = result.messages[2].content
    assert "failed" in content and "stdin closed" in content
    assert result.output == "ok"


async def test_unmarked_tools_skip_the_hook() -> None:
    @tool
    def ping() -> str:
        """Ping."""
        return "pong"

    async def approve(call: ToolCall) -> bool:
        raise AssertionError("should not be asked")

    call = ToolCall(id="1", name="ping", arguments={})
    model = ScriptedModel([Message.assistant(tool_calls=[call]), Message.assistant("ok")])
    result = await Agent(model, ToolRegistry([ping]), approve=approve).run("go")
    assert result.messages[2].content == "pong"


async def test_approval_is_traced() -> None:
    exporter = InMemoryExporter()

    async def approve(call: ToolCall) -> bool:
        return False

    model = ScriptedModel([request(), Message.assistant("ok")])
    agent = Agent(model, ToolRegistry([delete_file]), approve=approve, tracer=Tracer([exporter]))
    await agent.run("go")
    span = next(s for s in exporter.spans if s.kind == "approval")
    assert span.attributes["approved"] is False
