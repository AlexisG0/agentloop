"""Multi-agent delegation: a supervisor that hands tasks to specialised sub-agents."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field

from agentloop.agent import Agent, AgentError, RunResult, StopCondition
from agentloop.memory import ConversationWindow
from agentloop.models import ModelClient
from agentloop.tools import Tool, ToolRegistry
from agentloop.tracing import Tracer
from agentloop.usage import Price, Usage


@dataclass
class SubAgent:
    """A named specialist the supervisor can delegate to."""

    name: str
    description: str
    agent: Agent


@dataclass
class _SubTotals:
    usage: Usage = field(default_factory=Usage)
    cost: float | None = None


# Collector for the current supervisor run. Tasks spawned for parallel tool calls
# copy the context but share the object, so concurrent delegations add up.
_collector: ContextVar[_SubTotals | None] = ContextVar("sub_totals", default=None)


def delegation_tool(sub: SubAgent) -> Tool:
    """Expose a sub-agent as a tool taking a single ``task`` string.

    The sub-agent runs inside the calling tool span, so its trace nests under
    the supervisor's run. If it fails with an ``AgentError`` the error becomes
    the tool result, so the supervisor can retry or pick another specialist.
    """

    async def delegate(task: str) -> str:
        """Hand a self-contained task to the specialist.

        Args:
            task: Everything the specialist needs; it does not see this conversation.
        """
        try:
            res = await sub.agent.run(task)
            totals = _collector.get()
            if totals is not None:
                totals.usage += res.usage
                if res.cost is not None:
                    totals.cost = (totals.cost or 0.0) + res.cost
            return res.output
        except AgentError as exc:
            raise RuntimeError(f"{sub.name} failed: {exc}") from exc

    return Tool(delegate, name=f"delegate_to_{sub.name}", description=sub.description)


class Supervisor:
    """An agent whose tools are other agents.

    Each sub-agent is registered as ``delegate_to_<name>`` with its description,
    which is what the supervisor's model sees when choosing who to ask.
    """

    def __init__(
        self,
        model: ModelClient,
        sub_agents: list[SubAgent],
        *,
        tools: ToolRegistry | None = None,
        system_prompt: str | None = None,
        max_steps: int = 10,
        stop_when: StopCondition | None = None,
        memory: ConversationWindow | None = None,
        tracer: Tracer | None = None,
        price: Price | None = None,
    ) -> None:
        if not sub_agents:
            raise ValueError("a supervisor needs at least one sub-agent")
        registry = tools or ToolRegistry()
        for sub in sub_agents:
            registry.register(delegation_tool(sub))
            # Share the supervisor's tracer so sub-agent spans reach its exporters.
            if tracer is not None:
                sub.agent.tracer = tracer
        self.sub_agents = {s.name: s for s in sub_agents}
        self.agent = Agent(
            model,
            registry,
            system_prompt=system_prompt,
            max_steps=max_steps,
            stop_when=stop_when,
            memory=memory,
            tracer=tracer,
            price=price,
        )

    async def run(self, prompt: str) -> RunResult:
        """Run the supervisor agent, which may delegate to its sub-agents as tools.

        ``usage`` and ``cost`` on the result include what the sub-agents spent.
        """
        totals = _SubTotals()
        token = _collector.set(totals)
        try:
            result = await self.agent.run(prompt)
        finally:
            _collector.reset(token)
        result.usage += totals.usage
        if totals.cost is not None:
            result.cost = (result.cost or 0.0) + totals.cost
        return result
