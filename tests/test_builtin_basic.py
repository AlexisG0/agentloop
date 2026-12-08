import os
from pathlib import Path

import pytest

from agentloop import ToolCall, ToolRegistry, ToolResult
from agentloop.builtin import calculator, file_reader
from agentloop.builtin.calculator import evaluate


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("1 + 2 * 3", 7),
        ("2 * (3 + 4) ** 2", 98),
        ("-5 + +2", -3),
        ("7 // 2 + 7 % 2", 4),
        ("sqrt(16) + max(1, 2)", 6.0),
        ("pi * 2", 6.283185307179586),
    ],
)
def test_evaluate(expr: str, expected: float) -> None:
    assert evaluate(expr) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('ls')",
        "open('x')",
        "a + 1",
        "'a' * 3",
        "(1).real",
        "2 ** 100000",
        "1 +",
    ],
)
def test_evaluate_rejects_unsafe_or_invalid(expr: str) -> None:
    with pytest.raises(ValueError):
        evaluate(expr)


async def test_calculator_reports_errors_as_results() -> None:
    reg = ToolRegistry([calculator()])
    ok = await reg.execute(ToolCall(id="1", name="calculator", arguments={"expression": "2+2"}))
    assert ok.content == "4" and not ok.is_error
    bad = await reg.execute(ToolCall(id="2", name="calculator", arguments={"expression": "1/0"}))
    assert bad.is_error and "ZeroDivisionError" in bad.content


async def _read(reg: ToolRegistry, path: str) -> ToolResult:
    return await reg.execute(ToolCall(id="1", name="read_file", arguments={"path": path}))


async def test_file_reader(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_text("hello")
    (tmp_path / "big.txt").write_text("x" * 50)
    reg = ToolRegistry([file_reader(tmp_path, max_chars=10)])
    assert (await _read(reg, "sub/a.txt")).content == "hello"
    assert "truncated: 40" in (await _read(reg, "big.txt")).content
    assert (await _read(reg, "missing.txt")).is_error


async def test_file_reader_blocks_escapes(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("secret")
    os.symlink(tmp_path / "secret.txt", root / "link.txt")
    reg = ToolRegistry([file_reader(root)])
    for p in ["../secret.txt", str(tmp_path / "secret.txt"), "link.txt"]:
        res = await _read(reg, p)
        assert res.is_error and "outside the sandbox" in res.content
