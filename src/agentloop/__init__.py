"""agentloop: a small, readable agent framework."""

from agentloop.agent import Agent, AgentError, MaxStepsError, RunResult, RunState
from agentloop.messages import Message, Role, ToolCall, ToolResult
from agentloop.models import ModelClient, ModelError, ScriptedModel
from agentloop.tools import Tool, ToolError, ToolRegistry, tool

__version__ = "0.1.0.dev0"

__all__ = [
    "Agent",
    "AgentError",
    "MaxStepsError",
    "RunResult",
    "RunState",
    "Message",
    "ModelClient",
    "ModelError",
    "Role",
    "ScriptedModel",
    "Tool",
    "ToolCall",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "__version__",
    "tool",
]
