"""Run Python snippets in a subprocess with a hard timeout.

This is process isolation, not a security sandbox: the code runs with the
privileges of the current user. Use it with trusted models or inside a container.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile

from agentloop.tools import Tool, tool


def python_runner(*, timeout: float = 10.0, max_chars: int = 10_000) -> Tool:
    """Build a tool that runs code with ``python -I`` in a scratch directory."""

    @tool(name="run_python")
    async def run_python(code: str) -> str:
        """Run a Python script in a fresh interpreter and return what it prints.

        Args:
            code: The Python source to execute. Use print() to produce output.
        """
        with tempfile.TemporaryDirectory() as scratch:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                "-c",
                code,
                cwd=scratch,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                out, _ = await asyncio.wait_for(proc.communicate(), timeout)
            except TimeoutError:
                proc.kill()
                await proc.wait()
                raise TimeoutError(f"execution timed out after {timeout:g}s") from None
        text = out.decode("utf-8", errors="replace")
        cut = len(text) - max_chars
        failed = proc.returncode != 0
        if cut > 0:
            # On failure the end holds the traceback, so keep the tail instead of the head.
            text = (
                f"[truncated: {cut} earlier characters]\n{text[cut:]}"
                if failed
                else f"{text[:max_chars]}\n[truncated: {cut} more characters]"
            )
        if failed:
            raise RuntimeError(f"exit code {proc.returncode}\n{text}")
        return text

    return run_python
