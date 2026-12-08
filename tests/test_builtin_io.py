import httpx
import pytest

from agentloop import ToolCall, ToolRegistry, ToolResult
from agentloop.builtin import http_fetch, python_runner
from agentloop.builtin.http import is_allowed


@pytest.mark.parametrize(
    ("url", "ok"),
    [
        ("https://example.com/a", True),
        ("http://docs.example.com", True),
        ("https://evilexample.com", False),
        ("https://example.com.evil.org", False),
        ("https://user@evil.org@example.com", True),
        ("file:///etc/passwd", False),
        ("example.com", False),
    ],
)
def test_is_allowed(url: str, ok: bool) -> None:
    assert is_allowed(url, ["example.com"]) is ok


def _fetch_registry(handler: httpx.MockTransport) -> ToolRegistry:
    client = httpx.AsyncClient(transport=handler)
    return ToolRegistry([http_fetch(["example.com"], client=client, max_chars=20)])


async def _call(reg: ToolRegistry, name: str, **args: str) -> ToolResult:
    return await reg.execute(ToolCall(id="1", name=name, arguments=args))


async def test_fetch_returns_body_and_truncates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = "short" if request.url.path == "/s" else "y" * 30
        return httpx.Response(200, text=body)

    reg = _fetch_registry(httpx.MockTransport(handler))
    assert (await _call(reg, "http_fetch", url="https://example.com/s")).content == "short"
    assert "truncated: 10" in (await _call(reg, "http_fetch", url="https://example.com/l")).content


async def test_fetch_blocks_other_domains_without_requesting() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, text="x")

    reg = _fetch_registry(httpx.MockTransport(handler))
    res = await _call(reg, "http_fetch", url="https://other.org/")
    assert res.is_error and "domain not allowed" in res.content
    assert seen == []


async def test_fetch_checks_every_redirect_hop() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ok":
            return httpx.Response(302, headers={"location": "/final"})
        if request.url.path == "/final":
            return httpx.Response(200, text="done")
        return httpx.Response(302, headers={"location": "https://evil.org/x"})

    reg = _fetch_registry(httpx.MockTransport(handler))
    assert (await _call(reg, "http_fetch", url="https://example.com/ok")).content == "done"
    res = await _call(reg, "http_fetch", url="https://example.com/bad")
    assert res.is_error and "domain not allowed" in res.content


async def test_fetch_http_error_and_redirect_loop() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/loop":
            return httpx.Response(302, headers={"location": "/loop"})
        return httpx.Response(404)

    reg = _fetch_registry(httpx.MockTransport(handler))
    assert "HTTP 404" in (await _call(reg, "http_fetch", url="https://example.com/x")).content
    assert (
        "too many redirects"
        in (await _call(reg, "http_fetch", url="https://example.com/loop")).content
    )


async def test_python_runner_output_and_failure() -> None:
    reg = ToolRegistry([python_runner(max_chars=50)])
    ok = await _call(reg, "run_python", code="print(6 * 7)")
    assert ok.content.strip() == "42" and not ok.is_error
    bad = await _call(reg, "run_python", code="raise ValueError('boom')")
    assert bad.is_error and "exit code 1" in bad.content and "ValueError: boom" in bad.content
    big = await _call(reg, "run_python", code="print('z' * 200)")
    assert "truncated" in big.content


async def test_python_runner_timeout() -> None:
    reg = ToolRegistry([python_runner(timeout=0.5)])
    res = await _call(reg, "run_python", code="import time; time.sleep(30)")
    assert res.is_error and "timed out" in res.content
