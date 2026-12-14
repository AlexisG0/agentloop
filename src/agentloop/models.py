"""Model client interface and a scripted fake for deterministic tests."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Protocol, runtime_checkable

from agentloop.messages import Message


class ModelError(Exception):
    """Raised when a model cannot produce a response."""


@runtime_checkable
class ModelClient(Protocol):
    """Anything that turns a conversation into the next assistant message."""

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> Message:
        """Return the next assistant message for the conversation."""
        ...


ScriptItem = Message | Exception | Callable[[list[Message]], Message]


class ScriptedModel:
    """Replays queued responses in order and records every request it receives.

    Each queued item is a ``Message``, an exception to raise, or a callable that
    receives the conversation and returns a ``Message``. Running out of
    responses raises ``ModelError`` so a test never hangs or loops silently.
    """

    def __init__(self, responses: Iterable[ScriptItem] = ()) -> None:
        self._queue: list[ScriptItem] = list(responses)
        self.calls: list[tuple[list[Message], list[dict[str, Any]] | None]] = []

    def push(self, response: ScriptItem) -> None:
        """Queue one more response."""
        self._queue.append(response)

    @property
    def remaining(self) -> int:
        """Number of queued responses not yet consumed."""
        return len(self._queue)

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> Message:
        """Record the request and return the next scripted response."""
        # Snapshot so later mutation of the conversation does not alter the record.
        self.calls.append(([m.model_copy(deep=True) for m in messages], tools))
        if not self._queue:
            raise ModelError("ScriptedModel has no responses left")
        item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, Message):
            return item.model_copy(deep=True)
        return item(messages)
