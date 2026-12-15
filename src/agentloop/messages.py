"""Message and tool-call schemas shared by every part of the framework."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from agentloop.usage import Usage

Role = Literal["system", "user", "assistant", "tool"]


class ToolCall(BaseModel):
    """A request from the model to run a tool."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """One entry in a conversation."""

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    usage: Usage | None = None  # set by model clients on assistant replies

    @classmethod
    def system(cls, content: str) -> Message:
        """Build a system message."""
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> Message:
        """Build a user message."""
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str = "", tool_calls: list[ToolCall] | None = None) -> Message:
        """Build an assistant message, optionally with tool calls."""
        return cls(role="assistant", content=content, tool_calls=tool_calls or [])

    @classmethod
    def tool(cls, tool_call_id: str, content: str) -> Message:
        """Build a tool message answering the call ``tool_call_id``."""
        return cls(role="tool", content=content, tool_call_id=tool_call_id)


class ToolResult(BaseModel):
    """Outcome of running a tool call. Errors are data, not exceptions."""

    tool_call_id: str
    name: str
    content: str
    is_error: bool = False

    def to_message(self) -> Message:
        """Convert to the tool message sent back to the model."""
        return Message.tool(self.tool_call_id, self.content)
