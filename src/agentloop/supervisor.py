"""Multi-agent delegation: a supervisor that hands tasks to specialised sub-agents."""

from __future__ import annotations

from dataclasses import dataclass

from agentloop.agent import Agent, AgentError, RunResult, StopCondition
from agentloop.memory import ConversationWindow
from agentloop.models import ModelClient
from agentloop.tools import Tool, ToolRegistry
from agentloop.tracing import Tracer


@dataclass
class SubAgent:
    """A named specialist the supervisor can delegate to."""

    name: str
    description: str
    agent: Agent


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
            return (await sub.agent.run(task)).output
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
        )

    async def run(self, prompt: str) -> RunResult:
        """Run the supervisor agent, which may delegate to its sub-agents as tools."""
        return await self.agent.run(prompt)
