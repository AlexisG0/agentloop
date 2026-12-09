import pytest
from pydantic import BaseModel

from agentloop import (
    Message,
    ModelError,
    ScriptedModel,
    StructuredOutputError,
    structured,
)


class City(BaseModel):
    name: str
    population: int


async def test_valid_first_try() -> None:
    model = ScriptedModel([Message.assistant('{"name": "Lima", "population": 10}')])
    res = await structured(model, [Message.user("city?")], City)
    assert res.value == City(name="Lima", population=10)
    assert res.attempts == 1
    sent = model.calls[0][0]
    assert sent[0].role == "system" and "population" in sent[0].content


async def test_code_fence_is_accepted() -> None:
    reply = Message.assistant('```json\n{"name": "Lima", "population": 10}\n```')
    res = await structured(ScriptedModel([reply]), [Message.user("x")], City)
    assert res.value.name == "Lima"


async def test_retry_feeds_back_error() -> None:
    model = ScriptedModel(
        [
            Message.assistant("not json"),
            Message.assistant('{"name": "Lima", "population": "many"}'),
            Message.assistant('{"name": "Lima", "population": 10}'),
        ]
    )
    res = await structured(model, [Message.user("x")], City)
    assert res.attempts == 3
    second_request = model.calls[1][0]
    assert second_request[-1].role == "user"
    assert "not valid" in second_request[-1].content
    third_request = model.calls[2][0]
    assert "population" in third_request[-1].content


async def test_gives_up_after_retries() -> None:
    model = ScriptedModel([Message.assistant("{}")] * 2)
    with pytest.raises(StructuredOutputError) as info:
        await structured(model, [Message.user("x")], City, max_retries=1)
    assert "name" in info.value.last_error
    assert model.remaining == 0


async def test_zero_retries_and_model_error_passthrough() -> None:
    with pytest.raises(StructuredOutputError):
        await structured(ScriptedModel([Message.assistant("x")]), [], City, max_retries=0)
    with pytest.raises(ModelError):
        await structured(ScriptedModel([ModelError("down")]), [], City)
    with pytest.raises(ValueError):
        await structured(ScriptedModel(), [], City, max_retries=-1)
