"""agentloop: a small, readable agent framework."""

from agentloop.agent import Agent, AgentError, MaxStepsError, RunResult, RunState
from agentloop.memory import ConversationWindow, estimate_tokens
from agentloop.messages import Message, Role, ToolCall, ToolResult
from agentloop.models import ModelClient, ModelError, ScriptedModel
from agentloop.structured import StructuredOutputError, StructuredResult, structured
from agentloop.tools import Tool, ToolError, ToolRegistry, tool
from agentloop.vector import (
    Embedder,
    HashEmbedder,
    InMemoryVectorMemory,
    MemoryRecord,
    SearchHit,
    VectorMemory,
    memory_tools,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "Agent",
    "AgentError",
    "MaxStepsError",
    "RunResult",
    "RunState",
    "ConversationWindow",
    "Embedder",
    "HashEmbedder",
    "InMemoryVectorMemory",
    "MemoryRecord",
    "Message",
    "ModelClient",
    "ModelError",
    "Role",
    "ScriptedModel",
    "SearchHit",
    "StructuredOutputError",
    "StructuredResult",
    "Tool",
    "ToolCall",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "VectorMemory",
    "__version__",
    "estimate_tokens",
    "memory_tools",
    "structured",
    "tool",
]
