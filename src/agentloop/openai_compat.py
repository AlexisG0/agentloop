"""A model client for OpenAI-compatible chat completions endpoints."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from agentloop.messages import Message, ToolCall
from agentloop.models import ModelError
from agentloop.usage import Usage


class OpenAICompatibleClient:
    """Talks to any server that implements ``POST {base_url}/chat/completions``.

    Pass ``transport`` (for example ``httpx.MockTransport``) to run without a
    network. ``from_env`` reads ``AGENTLOOP_BASE_URL``, ``AGENTLOOP_API_KEY`` and
    ``AGENTLOOP_MODEL``.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._http = httpx.AsyncClient(timeout=timeout, transport=transport)

    @classmethod
    def from_env(cls, **kwargs: Any) -> OpenAICompatibleClient:
        """Build a client from ``AGENTLOOP_*`` environment variables."""
        model = os.environ.get("AGENTLOOP_MODEL")
        if not model:
            raise ModelError("AGENTLOOP_MODEL is not set")
        return cls(
            model,
            base_url=os.environ.get("AGENTLOOP_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.environ.get("AGENTLOOP_API_KEY"),
            **kwargs,
        )

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        await self._http.aclose()

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> Message:
        """Send the conversation and return the assistant reply."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [_encode(m) for m in messages],
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": spec} for spec in tools]
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        try:
            response = await self._http.post(
                f"{self.base_url}/chat/completions", json=payload, headers=headers
            )
        except httpx.HTTPError as exc:
            raise ModelError(f"request failed: {exc}") from exc
        if response.status_code >= 400:
            raise ModelError(f"HTTP {response.status_code}: {response.text[:200]}")
        return _decode(response)


def _encode(message: Message) -> dict[str, Any]:
    out: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        out["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
            }
            for c in message.tool_calls
        ]
    if message.tool_call_id is not None:
        out["tool_call_id"] = message.tool_call_id
    return out


def _decode(response: httpx.Response) -> Message:
    try:
        body = response.json()
        raw = body["choices"][0]["message"]
        calls = []
        for c in raw.get("tool_calls") or []:
            parsed = json.loads(c["function"].get("arguments") or "{}")
            if not isinstance(parsed, dict):
                raise ValueError("tool arguments must be a JSON object")
            calls.append(ToolCall(id=c["id"], name=c["function"]["name"], arguments=parsed))
        message = Message.assistant(raw.get("content") or "", calls)
        usage = body.get("usage")
        if usage:
            message.usage = Usage(
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
            )
        return message
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ModelError(f"malformed response: {exc}") from exc
