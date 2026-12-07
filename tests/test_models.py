import pytest

from agentloop import Message, ModelClient, ModelError, ScriptedModel, ToolCall


async def test_replays_in_order_and_records_calls() -> None:
    call = ToolCall(id="1", name="add", arguments={"a": 1})
    model = ScriptedModel([Message.assistant(tool_calls=[call]), Message.assistant("done")])
    specs = [{"name": "add"}]
    first = await model.complete([Message.user("hi")], specs)
    second = await model.complete([Message.user("again")])
    assert first.tool_calls == [call]
    assert second.content == "done"
    assert model.remaining == 0
    assert model.calls[0][1] == specs
    assert model.calls[1][0][0].content == "again"


async def test_exhausted_script_raises() -> None:
    with pytest.raises(ModelError):
        await ScriptedModel().complete([Message.user("x")])


async def test_exception_and_callable_items() -> None:
    model = ScriptedModel([ModelError("boom"), lambda msgs: Message.assistant(msgs[-1].content)])
    with pytest.raises(ModelError, match="boom"):
        await model.complete([])
    assert (await model.complete([Message.user("echo")])).content == "echo"


async def test_history_is_snapshotted_and_responses_copied() -> None:
    reply = Message.assistant("ok")
    model = ScriptedModel([reply])
    history = [Message.user("a")]
    out = await model.complete(history)
    history.append(out)
    out.content = "changed"
    assert len(model.calls[0][0]) == 1
    assert reply.content == "ok"


def test_scripted_model_satisfies_protocol() -> None:
    assert isinstance(ScriptedModel(), ModelClient)
