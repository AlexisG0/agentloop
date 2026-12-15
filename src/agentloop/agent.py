"""The core agent loop: call the model, run requested tools, repeat."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentloop.memory import ConversationWindow
from agentloop.messages import Message, ToolResult
from agentloop.models import ModelClient
from agentloop.tools import ToolRegistry
from agentloop.tracing import Tracer

StopReason = Literal["final_answer", "stop_condition"]
StopCondition = Callable[["RunState"], bool]


class AgentError(Exception):
    """Base class for errors raised by the agent loop."""

    def __init__(self, message: str, messages: list[Message] | None = None) -> None:
        super().__init__(message)
        self.messages = messages or []


class MaxStepsError(AgentError):
    """The model kept asking for tools past the step limit."""


class RunState(BaseModel):
    """What a stop condition can inspect after each step."""

    step: int
    messages: list[Message]
    tool_results: list[ToolResult] = Field(default_factory=list)


class RunResult(BaseModel):
    """Outcome of a finished run."""

    output: str
    messages: list[Message]
    steps: int
    stop_reason: StopReason


class Agent:
    """A model, a set of tools and a loop. Nothing else.

    Each step asks the model for the next message. If it requests tools they
    are executed (errors come back as tool results, so the model can recover)
    and the loop continues; a message without tool calls is the final answer.
    ``ModelError`` from the client propagates unchanged; exceeding
    ``max_steps`` raises ``MaxStepsError`` carrying the conversation so far.
    """

    def __init__(
        self,
        model: ModelClient,
        tools: ToolRegistry | None = None,
        *,
        system_prompt: str | None = None,
        max_steps: int = 10,
        stop_when: StopCondition | None = None,
        memory: ConversationWindow | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.model = model
        self.tools = tools or ToolRegistry()
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.stop_when = stop_when
        self.memory = memory
        self.tracer = tracer or Tracer()

    async def run(self, prompt: str) -> RunResult:
        """Run the loop on ``prompt`` until it answers, a stop condition fires or steps run out."""
        with self.tracer.span("agent.run", "run", prompt=prompt) as span:
            result = await self._run(prompt)
            span.attributes.update(steps=result.steps, stop_reason=result.stop_reason)
            return result

    async def _run(self, prompt: str) -> RunResult:
        messages: list[Message] = []
        if self.system_prompt:
            messages.append(Message.system(self.system_prompt))
        messages.append(Message.user(prompt))
        specs = self.tools.specs() or None

        for step in range(1, self.max_steps + 1):
            with self.tracer.span(f"step {step}", "step", step=step):
                result = await self._step(step, messages, specs)
            if result is not None:
                return result

        raise MaxStepsError(f"agent did not finish within {self.max_steps} steps", messages)

    async def _step(
        self, step: int, messages: list[Message], specs: list[dict[str, Any]] | None
    ) -> RunResult | None:
        view = await self.memory.fit(messages) if self.memory else messages
        with self.tracer.span("model.complete", "model", messages=len(view)):
            reply = await self.model.complete(view, specs)
        messages.append(reply)
        if not reply.tool_calls:
            return RunResult(
                output=reply.content, messages=messages, steps=step, stop_reason="final_answer"
            )
        results: list[ToolResult] = []
        for call in reply.tool_calls:
            with self.tracer.span(call.name, "tool", arguments=call.arguments) as tspan:
                res = await self.tools.execute(call)
                tspan.attributes["is_error"] = res.is_error
                if res.is_error:
                    tspan.status = "error"
                    tspan.error = res.content
            results.append(res)
        messages.extend(r.to_message() for r in results)
        if self.stop_when and self.stop_when(
            RunState(step=step, messages=messages, tool_results=results)
        ):
            return RunResult(
                output=reply.content, messages=messages, steps=step, stop_reason="stop_condition"
            )
        return None
