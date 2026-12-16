"""Planner/executor: plan with the model, run each step with an agent, re-plan on failure."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from agentloop.agent import Agent, AgentError
from agentloop.messages import Message
from agentloop.models import ModelClient
from agentloop.structured import structured
from agentloop.tracing import Tracer
from agentloop.usage import Usage

PLANNER_PROMPT = (
    "You are a planner. Break the goal into a short list of concrete steps, each "
    "small enough for one agent with tools to carry out. Keep steps in execution order."
)


class Plan(BaseModel):
    """An ordered list of step descriptions."""

    steps: list[str] = Field(min_length=1)


class StepOutcome(BaseModel):
    """What happened when one step was executed."""

    description: str
    status: Literal["done", "failed"]
    output: str


class PlanError(Exception):
    """The goal could not be completed within the re-planning budget."""

    def __init__(self, message: str, outcomes: list[StepOutcome]) -> None:
        super().__init__(message)
        self.outcomes = outcomes


class PlanResult(BaseModel):
    """A completed run: every executed step plus the number of re-plans used."""

    goal: str
    outcomes: list[StepOutcome]
    replans: int
    usage: Usage = Field(default_factory=Usage)  # planner calls plus every step's agent run
    cost: float | None = None  # sum of the agent's step costs; None without a price

    @property
    def output(self) -> str:
        """Output of the last successful step."""
        done = [o for o in self.outcomes if o.status == "done"]
        return done[-1].output if done else ""


class Planner:
    """Asks the model for a ``Plan`` via ``structured()``."""

    def __init__(self, model: ModelClient, *, max_retries: int = 2) -> None:
        self.model = model
        self.max_retries = max_retries

    async def plan(self, goal: str, history: list[StepOutcome] | None = None) -> Plan:
        """Plan ``goal``. With ``history``, plan only what is still left to do."""
        return (await self.plan_with_usage(goal, history))[0]

    async def plan_with_usage(
        self, goal: str, history: list[StepOutcome] | None = None
    ) -> tuple[Plan, Usage]:
        """Like ``plan``, also returning the tokens used by the planning calls."""
        prompt = f"Goal: {goal}"
        if history:
            lines = [f"- [{o.status}] {o.description}: {o.output}" for o in history]
            prompt += (
                "\n\nProgress so far:\n"
                + "\n".join(lines)
                + "\n\nThe last step failed. Plan the remaining steps only, "
                "taking the failure into account and not repeating finished work."
            )
        res = await structured(
            self.model,
            [Message.system(PLANNER_PROMPT), Message.user(prompt)],
            Plan,
            max_retries=self.max_retries,
        )
        usage = Usage.sum(m.usage for m in res.messages if m.usage)
        return res.value, usage


@dataclass
class _Totals:
    usage: Usage = field(default_factory=Usage)
    cost: float | None = None


class PlanExecutor:
    """Runs a plan step by step with an ``Agent``.

    A step fails when the agent raises ``AgentError`` (for example it ran out
    of steps). The planner is then asked for a new plan covering what is left,
    up to ``max_replans`` times; after that ``PlanError`` is raised. Model
    errors are not step failures and propagate.
    """

    def __init__(
        self,
        planner: Planner,
        agent: Agent,
        *,
        max_replans: int = 2,
        tracer: Tracer | None = None,
    ) -> None:
        if max_replans < 0:
            raise ValueError("max_replans must be >= 0")
        self.planner = planner
        self.agent = agent
        self.max_replans = max_replans
        self.tracer = tracer or agent.tracer

    async def run(self, goal: str) -> PlanResult:
        """Plan ``goal``, execute each step with the agent and re-plan when a step fails."""
        with self.tracer.span("plan.run", "plan", goal=goal) as span:
            result = await self._run(goal)
            span.attributes.update(steps=len(result.outcomes), replans=result.replans)
            return result

    async def _run(self, goal: str) -> PlanResult:
        outcomes: list[StepOutcome] = []
        replans = 0
        totals = _Totals()
        plan, used = await self.planner.plan_with_usage(goal)
        totals.usage += used
        while True:
            failed = False
            for description in plan.steps:
                outcome = await self._execute(goal, description, outcomes, totals)
                outcomes.append(outcome)
                if outcome.status == "failed":
                    failed = True
                    break
            if not failed:
                return PlanResult(
                    goal=goal,
                    outcomes=outcomes,
                    replans=replans,
                    usage=totals.usage,
                    cost=totals.cost,
                )
            if replans >= self.max_replans:
                raise PlanError(f"plan failed after {replans} re-plan(s)", outcomes)
            replans += 1
            with self.tracer.span("replan", "plan", attempt=replans):
                plan, used = await self.planner.plan_with_usage(goal, outcomes)
                totals.usage += used

    async def _execute(
        self, goal: str, description: str, outcomes: list[StepOutcome], totals: _Totals
    ) -> StepOutcome:
        done = [o for o in outcomes if o.status == "done"]
        prompt = f"Overall goal: {goal}\n"
        if done:
            prompt += "Completed so far:\n"
            prompt += "\n".join(f"- {o.description}: {o.output}" for o in done) + "\n"
        prompt += f"Current step: {description}"
        with self.tracer.span(description, "plan_step") as span:
            try:
                res = await self.agent.run(prompt)
            except AgentError as exc:
                span.attributes["status"] = "failed"
                return StepOutcome(description=description, status="failed", output=str(exc))
            span.attributes["status"] = "done"
            totals.usage += res.usage
            if res.cost is not None:
                totals.cost = (totals.cost or 0.0) + res.cost
            return StepOutcome(description=description, status="done", output=res.output)
