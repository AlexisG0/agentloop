# agentloop

A small, readable agent framework: typed tools, planning, memory, tracing and MCP support.

The goal is a minimal but solid way to build LLM agents without magic. Everything is
plain Python you can read in an afternoon.

> Status: early development. Only the project skeleton exists so far.

## Design principles

- **No magic.** The agent loop is a visible `while` loop over messages and tool calls.
- **Typed tools.** Tools are ordinary Python functions; their JSON schema comes from type hints and docstrings.
- **Providers behind an interface.** The core never imports a vendor SDK.
- **Deterministic tests.** Every feature is tested with a scripted fake model. Tests never touch the network.
- **Light dependencies.** pydantic, httpx and rich. Anything heavy lives behind an optional extra.

## Tools

Tools are plain typed functions. The JSON schema comes from the type hints and
the Google-style docstring; failures come back as error results the model can read.

```python
import asyncio
from agentloop import ToolCall, ToolRegistry, tool


@tool
def add(a: int, b: int = 1) -> int:
    """Add two integers.

    Args:
        a: The first number.
        b: The second number.
    """
    return a + b


registry = ToolRegistry([add])
print(registry.specs())
result = asyncio.run(registry.execute(ToolCall(id="1", name="add", arguments={"a": 2})))
print(result.content)  # 3
```

## Models

Providers sit behind the small `ModelClient` protocol: one async `complete(messages, tools)` that returns the next assistant `Message`. Tests use `ScriptedModel`, which replays queued responses (messages, exceptions or callables) and records every request:

```python
import asyncio
from agentloop import Message, ScriptedModel

model = ScriptedModel([Message.assistant("Hello!")])
reply = asyncio.run(model.complete([Message.user("hi")]))
print(reply.content)  # Hello!
```

## Development

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

Configuration is read from environment variables; see `.env.example`.

## License

MIT
