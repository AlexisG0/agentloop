import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from agentloop import Message, ModelError, OpenAICompatibleClient, ToolCall

Handler = Callable[[httpx.Request], httpx.Response]


def client(handler: Handler) -> OpenAICompatibleClient:
    return OpenAICompatibleClient("m", api_key="k", transport=httpx.MockTransport(handler))


async def test_text_reply_with_usage_and_request_shape() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hi"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    spec = {"name": "t", "description": "d", "parameters": {"type": "object"}}
    history = [
        Message.user("q"),
        Message.assistant("", [ToolCall(id="1", name="t", arguments={"a": 1})]),
        Message.tool("1", "out"),
    ]
    reply = await client(handler).complete(history, [spec])
    assert reply.content == "hi" and reply.usage is not None
    assert reply.usage.total_tokens == 7
    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["auth"] == "Bearer k"
    body = seen["body"]
    assert body["tools"] == [{"type": "function", "function": spec}]
    assert body["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    assert body["messages"][2]["tool_call_id"] == "1"


async def test_tool_calls_are_parsed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        call = {"id": "c1", "function": {"name": "add", "arguments": '{"x": 2}'}}
        message = {"content": None, "tool_calls": [call]}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    reply = await client(handler).complete([Message.user("q")])
    assert reply.tool_calls == [ToolCall(id="c1", name="add", arguments={"x": 2})]


def _bad_args() -> httpx.Response:
    call = {"id": "1", "function": {"name": "t", "arguments": "{oops"}}
    return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [call]}}]})


@pytest.mark.parametrize(
    "make",
    [
        lambda: httpx.Response(500, text="boom"),
        lambda: httpx.Response(200, json={"choices": []}),
        _bad_args,
    ],
)
async def test_failures_become_model_errors(make: Callable[[], httpx.Response]) -> None:
    with pytest.raises(ModelError):
        await client(lambda request: make()).complete([Message.user("q")])


async def test_network_error_becomes_model_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    with pytest.raises(ModelError):
        await client(handler).complete([Message.user("q")])


def test_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTLOOP_MODEL", raising=False)
    with pytest.raises(ModelError):
        OpenAICompatibleClient.from_env()
    monkeypatch.setenv("AGENTLOOP_MODEL", "x")
    monkeypatch.setenv("AGENTLOOP_BASE_URL", "http://localhost:8000/v1/")
    c = OpenAICompatibleClient.from_env()
    assert c.model == "x" and c.base_url == "http://localhost:8000/v1"
