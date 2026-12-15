"""A minimal MCP client: JSON-RPC over stdio, exposing server tools as ``Tool``s."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Any

from agentloop.tools import Tool, ToolError

PROTOCOL_VERSION = "2024-11-05"


class MCPError(Exception):
    """Raised when the server fails, answers with an error or misbehaves."""


class MCPTool(Tool):
    """A tool served by an MCP server.

    The server owns the schema, so arguments are forwarded as is and
    validation is left to the server.
    """

    def __init__(self, client: StdioMCPClient, spec: Mapping[str, Any]) -> None:
        # Deliberately not calling Tool.__init__: there is no Python function behind it.
        self.client = client
        self.name = str(spec["name"])
        self.description = str(spec.get("description", ""))
        self._schema: dict[str, Any] = dict(spec.get("inputSchema") or {"type": "object"})

    @property
    def parameters(self) -> dict[str, Any]:
        """JSON schema of the arguments, as declared by the server."""
        return self._schema

    async def run(self, arguments: dict[str, Any]) -> Any:
        """Forward the call to the server and return its result."""
        return await self.client.call_tool(self.name, arguments)


class StdioMCPClient:
    """Talks to an MCP server it launches as a subprocess.

    Messages are single-line JSON objects on stdin/stdout. Use it as an async
    context manager::

        async with StdioMCPClient(["python", "server.py"]) as client:
            tools = await client.tools()
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        timeout: float = 30.0,
    ) -> None:
        if not command:
            raise ValueError("command must not be empty")
        self.command = list(command)
        self.env = dict(env) if env is not None else None
        self.timeout = timeout
        self._proc: asyncio.subprocess.Process | None = None
        self._next_id = 0

    async def start(self) -> None:
        """Launch the server and run the initialize handshake."""
        if self._proc is not None:
            raise MCPError("client already started")
        env = {**os.environ, **self.env} if self.env is not None else None
        from agentloop import __version__  # deferred: the package imports this module

        try:
            self._proc = await asyncio.create_subprocess_exec(
                *self.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=env,
            )
        except OSError as exc:
            raise MCPError(f"cannot start MCP server {self.command[0]!r}: {exc}") from exc
        try:
            await self._request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "agentloop", "version": __version__},
                },
            )
            await self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        """Close stdin, then terminate the server if it does not exit promptly."""
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.stdin is not None:
            with contextlib.suppress(OSError):
                proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2)
        except TimeoutError:
            proc.kill()
            await proc.wait()

    async def __aenter__(self) -> StdioMCPClient:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def list_tools(self) -> list[dict[str, Any]]:
        """Raw tool descriptors from ``tools/list``, following pagination."""
        specs: list[dict[str, Any]] = []
        params: dict[str, Any] = {}
        while True:
            result = await self._request("tools/list", params)
            specs.extend(result.get("tools", []))
            cursor = result.get("nextCursor")
            if not cursor:
                return specs
            params = {"cursor": cursor}

    async def tools(self) -> list[Tool]:
        """The server's tools, ready to register with an agent."""
        return [MCPTool(self, spec) for spec in await self.list_tools()]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Call a tool and return its text content.

        Raises ``ToolError`` when the server flags the result as an error, so
        the agent sees it as a failed tool call.
        """
        result = await self._request("tools/call", {"name": name, "arguments": arguments})
        parts = [
            str(block.get("text", ""))
            if block.get("type") == "text"
            else f"[{block.get('type', 'unknown')} content omitted]"
            for block in result.get("content", [])
        ]
        text = "\n".join(parts)
        if result.get("isError"):
            raise ToolError(text or "the MCP tool reported an error")
        return text

    async def _send(self, message: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise MCPError("client is not running")
        try:
            proc.stdin.write((json.dumps(message) + "\n").encode())
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise MCPError("MCP server closed the connection") from exc

    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._next_id += 1
        request_id = self._next_id
        await self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        try:
            return await asyncio.wait_for(self._read_response(request_id, method), self.timeout)
        except TimeoutError:
            raise MCPError(f"MCP server did not answer '{method}' in {self.timeout}s") from None

    async def _read_response(self, request_id: int, method: str) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise MCPError("client is not running")
        while True:
            line = await proc.stdout.readline()
            if not line:
                raise MCPError(f"MCP server exited before answering '{method}'")
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate stray non-protocol output
            if not isinstance(message, dict) or message.get("id") != request_id:
                continue  # notifications and server-initiated requests are ignored
            if "error" in message:
                err = message["error"]
                raise MCPError(f"'{method}' failed: {err.get('message', err)}")
            result = message.get("result")
            return result if isinstance(result, dict) else {}
