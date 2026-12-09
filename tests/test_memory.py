from agentloop import (
    Agent,
    ConversationWindow,
    Message,
    ScriptedModel,
    ToolCall,
    ToolRegistry,
    tool,
)


def size(m: Message) -> int:
    return len(m.content)


def convo() -> list[Message]:
    return [
        Message.system("sys"),
        Message.user("a" * 10),
        Message.assistant("b" * 10),
        Message.user("c" * 10),
        Message.assistant("", [ToolCall(id="1", name="t", arguments={})]),
        Message.tool("1", "d" * 10),
        Message.assistant("e" * 10),
        Message.user("f" * 10),
    ]


async def test_no_trimming_under_budget() -> None:
    w = ConversationWindow(1000, count_tokens=size)
    assert await w.fit(convo()) == convo()


async def test_drops_oldest_and_keeps_system_and_last_user() -> None:
    w = ConversationWindow(35, count_tokens=size)
    view = await w.fit(convo())
    assert view[0].content == "sys"
    assert view[-1].content == "f" * 10
    assert Message.user("a" * 10) not in view
    assert sum(size(m) for m in view) <= 35


async def test_tool_pair_is_never_split() -> None:
    w = ConversationWindow(1, count_tokens=size)
    for budget in range(1, 80, 3):
        w.max_tokens = budget
        view = await w.fit(convo())
        ids = [m.tool_call_id for m in view if m.role == "tool"]
        calls = [c.id for m in view for c in m.tool_calls]
        assert ids == calls


async def test_summarizer_condenses_dropped_turns_once() -> None:
    seen: list[list[Message]] = []

    async def summarize(msgs: list[Message]) -> str:
        seen.append(msgs)
        return f"s{len(seen)}"

    def free_summary(m: Message) -> int:
        return 0 if m.content.startswith("Summary") else size(m)

    w = ConversationWindow(35, count_tokens=free_summary, summarizer=summarize)
    view = await w.fit(convo())
    assert view[1].role == "system" and "s1" in view[1].content
    assert w.summary == "s1"
    await w.fit(convo())
    assert len(seen) == 1  # nothing new was dropped


async def test_agent_sends_windowed_view_but_returns_full_history() -> None:
    @tool
    def ping() -> str:
        """Ping."""
        return "p" * 50

    model = ScriptedModel(
        [
            Message.assistant("", [ToolCall(id="1", name="ping", arguments={})]),
            Message.assistant("done"),
        ]
    )
    window = ConversationWindow(60, count_tokens=size)
    agent = Agent(model, ToolRegistry([ping]), memory=window)
    result = await agent.run("go")
    assert result.output == "done"
    assert len(result.messages) == 4
