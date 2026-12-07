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
