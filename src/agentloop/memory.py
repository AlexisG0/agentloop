"""Short-term memory: a token-aware window over the conversation."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

from agentloop.messages import Message

TokenCounter = Callable[[Message], int]
Summarizer = Callable[[list[Message]], Awaitable[str]]


def estimate_tokens(message: Message) -> int:
    """Rough token estimate (about 4 characters per token, plus overhead).

    Good enough for budgeting; pass your own counter for exact numbers.
    """
    chars = len(message.content)
    for call in message.tool_calls:
        chars += len(call.name) + len(json.dumps(call.arguments))
    return chars // 4 + 4


def _units(messages: list[Message]) -> list[list[Message]]:
    """Group messages so a tool-call message stays with its tool results."""
    units: list[list[Message]] = []
    for message in messages:
        if message.role == "tool" and units and units[-1][0].tool_calls:
            units[-1].append(message)
        else:
            units.append([message])
    return units


class ConversationWindow:
    """Fits a conversation into a token budget.

    The leading system messages and everything from the latest user message
    onward are always kept. The oldest remaining turns are dropped first, and
    a tool call is never separated from its results. If a ``summarizer`` is
    given, the dropped turns are condensed into one system message placed
    after the original system prompt; the summary is cached and only
    extended when more turns fall out of the window.
    """

    def __init__(
        self,
        max_tokens: int,
        *,
        count_tokens: TokenCounter = estimate_tokens,
        summarizer: Summarizer | None = None,
    ) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        self.max_tokens = max_tokens
        self.count_tokens = count_tokens
        self.summarizer = summarizer
        self._summary: str | None = None
        self._summarized = 0  # number of non-system messages already folded in

    @property
    def summary(self) -> str | None:
        """The running summary of dropped messages, or ``None`` if nothing was summarized yet."""
        return self._summary

    async def fit(self, messages: list[Message]) -> list[Message]:
        """Return the view of ``messages`` to send to the model."""
        head = 0
        while head < len(messages) and messages[head].role == "system":
            head += 1
        system, rest = messages[:head], messages[head:]

        last_user = max((i for i, m in enumerate(rest) if m.role == "user"), default=0)
        droppable, protected = _units(rest[:last_user]), rest[last_user:]

        fixed = sum(self.count_tokens(m) for m in system + protected)
        if self._summary:
            fixed += self.count_tokens(self._summary_message(self._summary))
        total = fixed + sum(self.count_tokens(m) for u in droppable for m in u)

        dropped: list[Message] = []
        while droppable and total > self.max_tokens:
            unit = droppable.pop(0)
            dropped.extend(unit)
            total -= sum(self.count_tokens(m) for m in unit)

        # Anything before the window start is "gone"; summarize what is new.
        gone = len(rest) - len(protected) - sum(len(u) for u in droppable)
        if self.summarizer and gone > self._summarized:
            fresh = rest[self._summarized : gone]
            prior = [self._summary_message(self._summary)] if self._summary else []
            self._summary = await self.summarizer(prior + fresh)
            self._summarized = gone

        view = list(system)
        if self.summarizer and self._summary:
            view.append(self._summary_message(self._summary))
        view.extend(m for u in droppable for m in u)
        view.extend(protected)
        return view

    @staticmethod
    def _summary_message(summary: str) -> Message:
        return Message.system(f"Summary of earlier conversation:\n{summary}")
