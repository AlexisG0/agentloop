"""Evaluation harness: task suites with expected outcomes and a pass-rate report."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from agentloop.agent import Agent, RunResult
from agentloop.usage import Usage


@dataclass(frozen=True)
class Check:
    """A named predicate over a finished run."""

    description: str
    test: Callable[[RunResult], bool]


def output_contains(text: str, *, case_sensitive: bool = False) -> Check:
    """Pass if the final answer contains ``text``."""

    def test(result: RunResult) -> bool:
        if case_sensitive:
            return text in result.output
        return text.lower() in result.output.lower()

    return Check(f"output contains {text!r}", test)


def output_equals(text: str) -> Check:
    """Pass if the final answer equals ``text`` once surrounding whitespace is stripped."""
    return Check(f"output equals {text!r}", lambda r: r.output.strip() == text.strip())


def output_matches(pattern: str) -> Check:
    """Pass if the regular expression ``pattern`` is found in the final answer."""
    compiled = re.compile(pattern)
    return Check(f"output matches /{pattern}/", lambda r: compiled.search(r.output) is not None)


def _count_calls(result: RunResult, name: str) -> int:
    return sum(1 for m in result.messages for c in m.tool_calls if c.name == name)


def called_tool(name: str, *, times: int | None = None) -> Check:
    """Pass if the model called tool ``name`` (exactly ``times`` times, when given)."""

    def test(result: RunResult) -> bool:
        count = _count_calls(result, name)
        return count == times if times is not None else count > 0

    suffix = "" if times is None else f" {times} time(s)"
    return Check(f"called tool {name!r}{suffix}", test)


def did_not_call_tool(name: str) -> Check:
    """Pass if the model never called tool ``name``."""
    return Check(f"did not call tool {name!r}", lambda r: _count_calls(r, name) == 0)


def max_steps(limit: int) -> Check:
    """Pass if the run finished in at most ``limit`` steps."""
    return Check(f"finished in at most {limit} step(s)", lambda r: r.steps <= limit)


@dataclass
class EvalTask:
    """One case: a prompt, a fresh agent to run it on, and the checks it must satisfy.

    ``build`` is called for every run so tasks never share state, which also
    means a scripted model is consumed once per run.
    """

    name: str
    prompt: str
    build: Callable[[], Agent]
    checks: Sequence[Check] = field(default_factory=tuple)


class TaskResult(BaseModel):
    """Outcome of one task."""

    name: str
    passed: bool
    failures: list[str] = Field(default_factory=list)  # descriptions of failed checks
    error: str | None = None  # set when the run itself raised
    steps: int = 0
    usage: Usage = Field(default_factory=Usage)
    cost: float | None = None
    duration: float = 0.0  # seconds


class EvalReport(BaseModel):
    """Results of a whole suite."""

    suite: str
    results: list[TaskResult]

    @property
    def passed(self) -> int:
        """Number of tasks that passed."""
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        """Fraction of tasks that passed; 0.0 for an empty suite."""
        return self.passed / len(self.results) if self.results else 0.0

    @property
    def usage(self) -> Usage:
        """Tokens spent by every task."""
        return Usage.sum(r.usage for r in self.results)

    @property
    def cost(self) -> float | None:
        """Total cost of the tasks that report one, or ``None`` if none does."""
        costs = [r.cost for r in self.results if r.cost is not None]
        return sum(costs) if costs else None

    def render(self) -> str:
        """Plain-text table with one line per task and a summary line."""
        width = max((len(r.name) for r in self.results), default=4)
        lines = [f"{self.suite}: {self.passed}/{len(self.results)} passed"]
        for r in self.results:
            cost = "-" if r.cost is None else f"{r.cost:.4f}"
            lines.append(
                f"  {'PASS' if r.passed else 'FAIL'}  {r.name:<{width}}  "
                f"steps={r.steps} tokens={r.usage.total_tokens} cost={cost}"
            )
            if r.error:
                lines.append(f"        error: {r.error}")
            lines.extend(f"        failed: {f}" for f in r.failures)
        total = "-" if self.cost is None else f"{self.cost:.4f}"
        lines.append(
            f"pass rate {self.pass_rate:.0%}, tokens={self.usage.total_tokens}, cost={total}"
        )
        return "\n".join(lines)


class EvalSuite:
    """A named collection of tasks that can be run and scored."""

    def __init__(self, name: str, tasks: Iterable[EvalTask] = ()) -> None:
        self.name = name
        self.tasks: list[EvalTask] = list(tasks)

    def add(self, task: EvalTask) -> None:
        """Append a task."""
        self.tasks.append(task)

    async def run(self) -> EvalReport:
        """Run the tasks one after another and score them.

        A task whose run raises (model error, max steps...) fails with the
        error recorded; it never stops the rest of the suite.
        """
        return EvalReport(suite=self.name, results=[await _run_task(t) for t in self.tasks])


async def _run_task(task: EvalTask) -> TaskResult:
    start = time.perf_counter()
    try:
        result = await task.build().run(task.prompt)
    except Exception as exc:  # a failing run is a failed task, not a crashed suite
        return TaskResult(
            name=task.name,
            passed=False,
            error=f"{type(exc).__name__}: {exc}",
            duration=time.perf_counter() - start,
        )
    failures: list[str] = []
    for check in task.checks:
        try:
            ok = check.test(result)
        except Exception as exc:
            failures.append(f"{check.description} (check raised {type(exc).__name__}: {exc})")
            continue
        if not ok:
            failures.append(check.description)
    return TaskResult(
        name=task.name,
        passed=not failures,
        failures=failures,
        steps=result.steps,
        usage=result.usage,
        cost=result.cost,
        duration=time.perf_counter() - start,
    )
