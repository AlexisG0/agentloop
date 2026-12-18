"""agentloop: a small, readable agent framework."""

from agentloop.agent import Agent, AgentError, Approver, MaxStepsError, RunResult, RunState
from agentloop.evals import Check, EvalReport, EvalSuite, EvalTask, TaskResult
from agentloop.mcp import MCPError, MCPTool, StdioMCPClient
from agentloop.memory import ConversationWindow, estimate_tokens
from agentloop.messages import Message, Role, ToolCall, ToolResult
from agentloop.models import ModelClient, ModelError, ScriptedModel
from agentloop.openai_compat import OpenAICompatibleClient
from agentloop.planner import Plan, PlanError, PlanExecutor, Planner, PlanResult, StepOutcome
from agentloop.structured import StructuredOutputError, StructuredResult, structured
from agentloop.supervisor import SubAgent, Supervisor, delegation_tool
from agentloop.tools import Tool, ToolError, ToolRegistry, tool
from agentloop.tracing import (
    ConsoleExporter,
    InMemoryExporter,
    JsonlExporter,
    Span,
    SpanExporter,
    Tracer,
    read_jsonl,
    render_trace,
)
from agentloop.usage import Price, Usage
from agentloop.vector import (
    Embedder,
    HashEmbedder,
    InMemoryVectorMemory,
    MemoryRecord,
    SearchHit,
    VectorMemory,
    memory_tools,
)

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "Approver",
    "AgentError",
    "MaxStepsError",
    "RunResult",
    "RunState",
    "ConsoleExporter",
    "ConversationWindow",
    "Check",
    "Embedder",
    "EvalReport",
    "EvalSuite",
    "EvalTask",
    "HashEmbedder",
    "InMemoryExporter",
    "InMemoryVectorMemory",
    "JsonlExporter",
    "MCPError",
    "MCPTool",
    "MemoryRecord",
    "Message",
    "ModelClient",
    "ModelError",
    "OpenAICompatibleClient",
    "Plan",
    "PlanError",
    "PlanExecutor",
    "PlanResult",
    "Planner",
    "Price",
    "Usage",
    "StdioMCPClient",
    "StepOutcome",
    "SubAgent",
    "Supervisor",
    "Role",
    "ScriptedModel",
    "SearchHit",
    "Span",
    "SpanExporter",
    "StructuredOutputError",
    "StructuredResult",
    "TaskResult",
    "Tool",
    "Tracer",
    "ToolCall",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "VectorMemory",
    "__version__",
    "delegation_tool",
    "estimate_tokens",
    "memory_tools",
    "read_jsonl",
    "render_trace",
    "structured",
    "tool",
]
