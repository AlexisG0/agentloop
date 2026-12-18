"""The examples must run end to end on the scripted model, offline."""

import sqlite3
import sys
from pathlib import Path

import httpx
import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))

import _common  # type: ignore[import-not-found]  # noqa: E402
import eval_research  # type: ignore[import-not-found]  # noqa: E402
import file_organizer  # type: ignore[import-not-found]  # noqa: E402
import research_assistant  # type: ignore[import-not-found]  # noqa: E402
import sql_agent  # type: ignore[import-not-found]  # noqa: E402

from agentloop import Message, ScriptedModel, ToolCall, ToolRegistry, ToolResult  # noqa: E402


async def test_research_assistant_cites_the_note() -> None:
    out = await research_assistant.main("How should I handle retries?")
    assert "retries.md" in out


async def test_research_eval_catches_the_weak_run() -> None:
    report = await eval_research.main()
    good, weak = report.results
    assert good.passed
    assert not weak.passed and len(weak.failures) == 2
    assert report.pass_rate == 0.5


async def test_sql_agent_answers_from_the_database() -> None:
    assert "Grace" in await sql_agent.main("Who spent the most?")


async def test_sql_tools_are_read_only() -> None:
    conn = sqlite3.connect(":memory:")
    sql_agent.seed_demo(conn)
    registry = sql_agent.sql_tools(conn)
    drop = ToolCall(id="1", name="run_query", arguments={"sql": "DROP TABLE orders"})
    assert (await registry.execute(drop)).is_error
    count = ToolCall(id="2", name="run_query", arguments={"sql": "SELECT COUNT(*) FROM orders"})
    ok = await registry.execute(count)
    assert not ok.is_error and "3" in ok.content


async def _query(registry: ToolRegistry, sql: str) -> ToolResult:
    return await registry.execute(ToolCall(id="q", name="run_query", arguments={"sql": sql}))


async def test_sql_tools_reject_writes_hidden_behind_with() -> None:
    conn = sqlite3.connect(":memory:")
    sql_agent.seed_demo(conn)
    registry = sql_agent.sql_tools(conn)
    assert (await _query(registry, "WITH x AS (SELECT 1) DELETE FROM orders")).is_error
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 3


async def test_sql_tools_report_errors_and_truncate() -> None:
    conn = sqlite3.connect(":memory:")
    sql_agent.seed_demo(conn)
    registry = sql_agent.sql_tools(conn, max_rows=2)
    bad = await _query(registry, "SELECT * FROM missing")
    assert bad.is_error and "sql error" in bad.content
    assert (await _query(registry, "SELECT 1; DROP TABLE orders")).is_error
    big = await _query(registry, "SELECT id FROM orders")
    assert "[truncated at 2 rows]" in big.content


async def test_file_organizer_cannot_leave_its_folder(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.txt").write_text("x")
    registry = file_organizer.organizer_tools(root)
    args = {"source": "a.txt", "destination": "../a.txt"}
    assert (await registry.execute(ToolCall(id="1", name="move_file", arguments=args))).is_error
    assert (root / "a.txt").exists() and not (tmp_path / "a.txt").exists()


async def test_file_organizer_moves_approved_files(tmp_path: Path) -> None:
    (tmp_path / "report.txt").write_text("x")
    (tmp_path / "photo.png").write_bytes(b"x")
    asked: list[str] = []

    async def approve(call: ToolCall) -> bool:
        asked.append(call.arguments["source"])
        return True

    await file_organizer.main(str(tmp_path), approve)
    assert sorted(asked) == ["photo.png", "report.txt"]
    assert (tmp_path / "text" / "report.txt").exists()
    assert (tmp_path / "images" / "photo.png").exists()


async def test_file_organizer_respects_denial(tmp_path: Path) -> None:
    (tmp_path / "report.txt").write_text("x")
    (tmp_path / "photo.png").write_bytes(b"x")

    async def deny(call: ToolCall) -> bool:
        return False

    await file_organizer.main(str(tmp_path), deny)
    assert (tmp_path / "report.txt").exists()
    assert not (tmp_path / "text").exists()


def test_model_from_env_defaults_to_scripted() -> None:
    assert isinstance(_common.model_from_env([Message.assistant("hi")], {}), ScriptedModel)


def test_model_from_env_requires_all_variables() -> None:
    with pytest.raises(SystemExit):
        _common.model_from_env([], {"AGENTLOOP_BASE_URL": "http://x"})


async def test_openai_compat_model_parses_tool_calls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        call = {"id": "c1", "function": {"name": "add", "arguments": '{"a": 1}'}}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": None, "tool_calls": [call]}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    client = httpx.AsyncClient(base_url="http://x/v1", transport=httpx.MockTransport(handler))
    model = _common.OpenAICompatModel("http://x/v1", "k", "m", client=client)
    reply = await model.complete([Message.user("hi")], [{"name": "add", "parameters": {}}])
    assert reply.tool_calls[0].arguments == {"a": 1}
    assert reply.usage is not None and reply.usage.input_tokens == 5
