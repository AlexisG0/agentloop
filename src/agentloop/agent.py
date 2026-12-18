"""The core agent loop: call the model, run requested tools, repeat."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentloop.memory import ConversationWindow
from agentloop.messages import Message, ToolCall, ToolResult
from agentloop.models import ModelClient
from agentloop.tools import ToolRegistry
from agentloop.tracing import Tracer
from agentloop.usage import Price, Usage

StopReason = Literal["final_answer", "stop_condition"]
StopCondition = Callable[["RunState"], bool]
Approver = Callable[[ToolCall], Awaitable[bool]]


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
    usage: Usage = Field(default_factory=Usage)
    cost: float | None = None  # only set when the agent has a price


class Agent:
    """A model, a set of tools and a loop. Nothing else.

    Each step asks the model for the next message. If it requests tools they
    are executed (errors come back as tool results, so the model can recover)
    and the loop continues; a message without tool calls is the final answer.
    ``ModelError`` from the client propagates unchanged; exceeding
    ``max_steps`` raises ``MaxStepsError`` carrying the conversation so far.

    Tools marked ``requires_approval`` only run if the async ``approve(call)``
    callback returns true. A denial, or a missing callback, is reported to the
    model as an error tool result and the tool is not executed.

    The tool calls of one reply run concurrently; results keep the order of the
    calls. ``max_concurrency`` caps how many run at once (default: no cap).
    Approval prompts are asked one at a time so a human never faces several
    at once. If the approver itself raises, the tool is not run and the model
    sees an error tool result.

    ``tool_timeout`` bounds each tool execution in seconds (approval time not
    included). A tool that overruns is cancelled and the model sees an error
    tool result, so one hung tool cannot stall the whole run.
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
        approve: Approver | None = None,
        price: Price | None = None,
        max_concurrency: int | None = None,
        tool_timeout: float | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if tool_timeout is not None and tool_timeout <= 0:
            raise ValueError("tool_timeout must be positive")
        self.tool_timeout = tool_timeout
        self.model = model
        self.tools = tools or ToolRegistry()
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.stop_when = stop_when
        self.memory = memory
        self.tracer = tracer or Tracer()
        self.approve = approve
        self.price = price
        self.max_concurrency = max_concurrency

    async def run(self, prompt: str) -> RunResult:
        """Run the loop on ``prompt`` until it answers, a stop condition fires or steps run out."""
        with self.tracer.span("agent.run", "run", prompt=prompt) as span:
            result = await self._run(prompt)
            # Every model reply carries its own usage; the run total is their sum.
            result.usage = Usage.sum(m.usage for m in result.messages if m.usage)
            if self.price:
                result.cost = self.price.cost(result.usage)
            span.attributes.update(
                steps=result.steps,
                stop_reason=result.stop_reason,
                input_tokens=result.usage.input_tokens,
                output_tokens=result.usage.output_tokens,
            )
            if result.cost is not None:
                span.attributes["cost"] = result.cost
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
        limit = asyncio.Semaphore(self.max_concurrency) if self.max_concurrency else None
        approval_lock = asyncio.Lock()
        results = list(
            await asyncio.gather(
                *(self._traced_execute(c, limit, approval_lock) for c in reply.tool_calls)
            )
        )
        messages.extend(r.to_message() for r in results)
        if self.stop_when and self.stop_when(
            RunState(step=step, messages=messages, tool_results=results)
        ):
            return RunResult(
                output=reply.content, messages=messages, steps=step, stop_reason="stop_condition"
            )
        return None

    async def _traced_execute(
        self, call: ToolCall, limit: asyncio.Semaphore | None, approval_lock: asyncio.Lock
    ) -> ToolResult:
        async def go() -> ToolResult:
            with self.tracer.span(call.name, "tool", arguments=call.arguments) as tspan:
                res = await self._execute(call, approval_lock)
                tspan.attributes["is_error"] = res.is_error
                if res.is_error:
                    tspan.status = "error"
                    tspan.error = res.content
                return res

        if limit is None:
            return await go()
        async with limit:
            return await go()

    async def _execute(self, call: ToolCall, approval_lock: asyncio.Lock) -> ToolResult:
        if call.name in self.tools and self.tools.get(call.name).requires_approval:
            if self.approve is None:
                return ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    content=f"Tool '{call.name}' requires approval but no approver is configured",
                    is_error=True,
                )
            with self.tracer.span(f"approve {call.name}", "approval") as aspan:
                try:
                    async with approval_lock:
                        approved = await self.approve(call)
                except Exception as exc:  # a broken approver must never run the tool
                    aspan.attributes["approved"] = False
                    aspan.status = "error"
                    aspan.error = str(exc)
                    return ToolResult(
                        tool_call_id=call.id,
                        name=call.name,
                        content=f"Approval for '{call.name}' failed: {exc}",
                        is_error=True,
                    )
                aspan.attributes["approved"] = approved
            if not approved:
                return ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    content=f"The user denied permission to run '{call.name}'",
                    is_error=True,
                )
        try:
            return await asyncio.wait_for(self.tools.execute(call), self.tool_timeout)
        except TimeoutError:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=f"Tool '{call.name}' timed out after {self.tool_timeout} seconds",
                is_error=True,
            )
