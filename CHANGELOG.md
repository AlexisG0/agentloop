# Changelog

## Unreleased

- `OpenAICompatibleClient`: a model client for OpenAI-compatible chat
  completions endpoints, configurable from `AGENTLOOP_*` variables.
- `Agent(tool_timeout=...)` cancels tools that run too long and reports an
  error tool result to the model.

## 0.1.0 - 2026-12-18

First release.

- Typed tool registry: JSON schema built from type hints and docstrings.
- Model client interface and a scripted fake model for deterministic tests.
- Agent loop with max steps, stop conditions and clear error surfaces.
- Built-in tools: calculator, sandboxed file reader, HTTP fetch with a domain
  allowlist, subprocess Python runner with a timeout.
- Structured outputs validated with pydantic, with retries that feed errors back.
- Short-term memory (token-aware window with a summarization hook) and long-term
  vector memory with an in-memory implementation.
- Tracing: spans per step and tool call, JSONL exporter, rich console renderer.
- Planner/executor with re-planning, and a supervisor delegating to sub-agents.
- Stdio MCP client exposing server tools to agents.
- Human approval hook for sensitive tools.
- Token and cost accounting per run.
- Async execution with parallel tool calls.
- Examples: research assistant, SQL agent, file organizer.
- Evaluation harness with task suites and a pass-rate report.
- Architecture overview and API reference in `docs/`.
