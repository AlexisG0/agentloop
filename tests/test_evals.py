import pytest

from agentloop import Agent, Message, Price, ScriptedModel, ToolCall, ToolRegistry, Usage, tool
from agentloop.evals import (
    Check,
    EvalSuite,
    EvalTask,
    called_tool,
    did_not_call_tool,
    max_steps,
    output_contains,
    output_equals,
    output_matches,
)

PRICE = Price(input_per_mtok=3, output_per_mtok=15)


@tool
def ping() -> str:
    """Return pong."""
    return "pong"


def reply(text: str = "", calls: list[ToolCall] | None = None) -> Message:
    msg = Message.assistant(text, calls)
    msg.usage = Usage(input_tokens=1_000, output_tokens=500)
    return msg


def answering(text: str) -> EvalTask:
    return EvalTask(
        "answer",
        "hi",
        lambda: Agent(ScriptedModel([reply(text)]), price=PRICE),
        [output_contains("HELLO"), output_equals("hello world"), output_matches(r"w.rld")],
    )


async def test_passing_task_reports_usage_and_cost() -> None:
    report = await EvalSuite("s", [answering("hello world")]).run()
    r = report.results[0]
    assert r.passed and r.failures == [] and r.error is None
    assert r.steps == 1 and r.usage.total_tokens == 1500
    assert r.cost == pytest.approx(0.0105)
    assert report.pass_rate == 1.0 and report.cost == pytest.approx(0.0105)


async def test_failed_checks_are_listed() -> None:
    report = await EvalSuite("s", [answering("goodbye")]).run()
    r = report.results[0]
    assert not r.passed
    assert len(r.failures) == 3
    assert r.failures[0] == "output contains 'HELLO'"


async def test_tool_and_step_checks() -> None:
    def build() -> Agent:
        call = ToolCall(id="1", name="ping")
        model = ScriptedModel([reply(calls=[call]), reply("done")])
        return Agent(model, ToolRegistry([ping]))

    task = EvalTask(
        "tools",
        "go",
        build,
        [called_tool("ping", times=1), did_not_call_tool("other"), max_steps(2)],
    )
    tight = EvalTask("tight", "go", build, [max_steps(1), called_tool("ping", times=2)])
    report = await EvalSuite("s", [task, tight]).run()
    assert [r.passed for r in report.results] == [True, False]
    assert report.results[1].failures == [
        "finished in at most 1 step(s)",
        "called tool 'ping' 2 time(s)",
    ]


async def test_run_error_fails_task_but_not_suite() -> None:
    broken = EvalTask("broken", "x", lambda: Agent(ScriptedModel()), [output_contains("a")])
    report = await EvalSuite("s", [broken, answering("hello world")]).run()
    assert [r.passed for r in report.results] == [False, True]
    assert report.results[0].error is not None and "ModelError" in report.results[0].error
    assert report.pass_rate == 0.5
    assert report.cost == pytest.approx(0.0105)  # only the task that reported a cost


async def test_raising_check_is_a_failure() -> None:
    def boom(_: object) -> bool:
        raise RuntimeError("bad check")

    task = EvalTask("t", "x", lambda: Agent(ScriptedModel([reply("ok")])), [Check("boom", boom)])
    report = await EvalSuite("s", [task]).run()
    assert not report.results[0].passed
    assert "bad check" in report.results[0].failures[0]


async def test_empty_suite_and_render() -> None:
    empty = await EvalSuite("none").run()
    assert empty.pass_rate == 0.0 and empty.cost is None
    report = await EvalSuite("s", [answering("goodbye"), answering("hello world")]).run()
    text = report.render()
    assert text.splitlines()[0] == "s: 1/2 passed"
    assert "FAIL" in text and "PASS" in text and "pass rate 50%" in text
