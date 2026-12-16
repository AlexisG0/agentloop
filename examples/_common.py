"""Shared helpers: pick a model from the environment, defaulting to a scripted one.

By default every example runs offline on a ``ScriptedModel``. Set
``AGENTLOOP_BASE_URL``, ``AGENTLOOP_API_KEY`` and ``AGENTLOOP_MODEL`` (see
``.env.example``) to use any OpenAI-compatible chat completions endpoint.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

import httpx

from agentloop import Message, ModelClient, ModelError, ScriptedModel, ToolCall, Usage


class OpenAICompatModel:
    """Minimal client for OpenAI-compatible ``/chat/completions`` endpoints."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )

    async def complete(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> Message:
        """Send the conversation and convert the first choice into a ``Message``."""
        payload: dict[str, Any] = {"model": self.model, "messages": [_to_wire(m) for m in messages]}
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
        try:
            response = await self._client.post("/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()
            raw = data["choices"][0]["message"]
            calls = [
                ToolCall(
                    id=c["id"],
                    name=c["function"]["name"],
                    arguments=json.loads(c["function"]["arguments"] or "{}"),
                )
                for c in raw.get("tool_calls") or []
            ]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise ModelError(f"model request failed: {exc}") from exc
        reply = Message.assistant(raw.get("content") or "", calls)
        if usage := data.get("usage"):
            reply.usage = Usage(
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
            )
        return reply


def _to_wire(m: Message) -> dict[str, Any]:
    wire: dict[str, Any] = {"role": m.role, "content": m.content}
    if m.tool_calls:
        wire["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
            }
            for c in m.tool_calls
        ]
    if m.tool_call_id:
        wire["tool_call_id"] = m.tool_call_id
    return wire


def model_from_env(script: list[Message], env: Mapping[str, str] | None = None) -> ModelClient:
    """Return a real model if the environment configures one, else a scripted one."""
    env = os.environ if env is None else env
    if env.get("AGENTLOOP_BASE_URL"):
        try:
            return OpenAICompatModel(
                env["AGENTLOOP_BASE_URL"], env["AGENTLOOP_API_KEY"], env["AGENTLOOP_MODEL"]
            )
        except KeyError as exc:
            raise SystemExit(f"missing environment variable {exc}; see .env.example") from exc
    return ScriptedModel(script)
