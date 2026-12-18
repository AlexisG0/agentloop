# API reference

Everything listed here is importable from the top-level `agentloop` package.
See [architecture.md](architecture.md) for how the pieces fit together.

## Messages

| Name | Description |
| --- | --- |
| `Role` | Literal of message roles: `system`, `user`, `assistant`, `tool`. |
| `Message` | One conversation entry. Constructors: `Message.system(text)`, `Message.user(text)`, `Message.assistant(text="", tool_calls=None)`, `Message.tool(tool_call_id, text)`. Assistant messages may carry `usage`. |
| `ToolCall` | A request from the model: `id`, `name`, `arguments`. |
| `ToolResult` | The outcome of a call: `tool_call_id`, `content`, `name`, `is_error`. `to_message()` turns it into a tool message. |

## Tools

| Name | Description |
| --- | --- |
| `tool` | Decorator (`@tool` or `@tool(name=..., description=..., requires_approval=...)`) turning a typed function into a `Tool`. |
| `Tool` | A function plus the JSON schema built from its hints and docstring. `spec()` gives the schema sent to the model; `await run(arguments)` validates and calls. Parameters need type hints; `*args` and `**kwargs` are rejected. |
| `ToolRegistry` | A named collection. `register(tool)`, `get(name)`, `specs()`, `await execute(call)` which always returns a `ToolResult`. |
| `ToolError` | Raised for invalid tool definitions and unknown tools. |

Built-in tool factories live in `agentloop.builtin`: `calculator()`,
`file_reader(root)`, `http_fetch(allowed_domains)` and `python_runner(timeout=...)`.

## Models

| Name | Description |
| --- | --- |
| `ModelClient` | Protocol: `async complete(messages, tools=None) -> Message`. |
| `ScriptedModel` | Replays queued `Message`s, exceptions or callables; records `calls`; `push()` adds a reply, `remaining` counts the unused ones. Running dry raises `ModelError`. |
| `OpenAICompatibleClient` | `OpenAICompatibleClient(model, *, base_url, api_key, timeout, transport)`: chat completions client with tool calls and usage; `from_env()` reads `AGENTLOOP_*`; `aclose()` closes it. |
| `ModelError` | Raised by clients for provider failures. The agent never swallows it. |

## Agent

| Name | Description |
| --- | --- |
| `Agent` | `Agent(model, tools=None, *, system_prompt, max_steps=10, stop_when, memory, tracer, approve, price, max_concurrency, tool_timeout)`. `await run(prompt)` returns a `RunResult`. |
| `RunResult` | `output`, `messages`, `steps`, `stop_reason`, `usage`, `cost`. |
| `RunState` | What `stop_when` receives after each tool step: `step`, `messages`, `tool_results`. |
| `Approver` | Async callback `(ToolCall) -> bool` consulted for tools with `requires_approval`. |
| `AgentError` | Base class for run failures. |
| `MaxStepsError` | The step budget ran out; carries the conversation so far. |

## Structured output

| Name | Description |
| --- | --- |
| `structured` | `await structured(model, messages, Schema, max_retries=2)` validates the reply against a pydantic model and retries with the error as feedback. |
| `StructuredResult` | `value` (the validated instance) and the `messages` exchanged. |
| `StructuredOutputError` | Raised when retries are exhausted. |

## Memory

| Name | Description |
| --- | --- |
| `ConversationWindow` | `ConversationWindow(max_tokens, *, count_tokens, summarizer)`. `await fit(messages)` returns the trimmed conversation; `summary` holds the running summary. |
| `estimate_tokens` | The default, approximate token counter for a `Message`. |
| `VectorMemory` | Protocol: `add(text, metadata)`, `search(query, k, where=...)`, `delete(id)`. |
| `InMemoryVectorMemory` | Brute-force cosine implementation, built from an `Embedder`. |
| `Embedder` | Protocol: `async embed(texts) -> list[list[float]]`. |
| `HashEmbedder` | Deterministic, dependency-free embedder for tests and demos. |
| `MemoryRecord` | A stored text with `id` and `metadata`. |
| `SearchHit` | A `record` with its similarity `score`. |
| `memory_tools` | `memory_tools(memory, k=3)` returns `remember` and `recall` tools. |

## Tracing

| Name | Description |
| --- | --- |
| `Tracer` | `Tracer(exporters=...)`; `with tracer.span(name, kind, **attributes)` opens a nested span. |
| `Span` | `id`, `trace_id`, `parent_id`, `name`, `kind`, `start`, `end`, `status`, `error`, `attributes`, and `duration`. |
| `SpanExporter` | Protocol with one method, `export(span)`. |
| `InMemoryExporter` | Collects spans in `spans`. |
| `JsonlExporter` | Appends one JSON line per span to a file. |
| `ConsoleExporter` | Prints finished spans with rich. |
| `read_jsonl` | Loads spans written by `JsonlExporter`. |
| `render_trace` | Draws a list of spans as a tree on a rich console. |

## Cost

| Name | Description |
| --- | --- |
| `Usage` | `input_tokens`, `output_tokens`, `total_tokens`; supports `+` and `Usage.sum(items)`. |
| `Price` | `Price(input_per_mtok, output_per_mtok)`, in currency units per million tokens; `cost(usage)` returns the amount. |

## Planning and delegation

| Name | Description |
| --- | --- |
| `Planner` | `Planner(model, max_retries=2)`. `await plan(goal, history=None)` returns a `Plan`. |
| `Plan` | `steps`: an ordered, non-empty list of step descriptions. |
| `PlanExecutor` | `PlanExecutor(planner, agent, *, max_replans=2, tracer)`. `await run(goal)` returns a `PlanResult`. |
| `PlanResult` | `goal`, `outcomes`, `replans`, final `output`, plus rolled-up `usage` and `cost`. |
| `StepOutcome` | `description`, `status` (`done` or `failed`) and `output` of one executed step. |
| `PlanError` | Raised when re-planning is exhausted; carries the `outcomes` so far. |
| `Supervisor` | `Supervisor(model, sub_agents, *, tools, system_prompt, max_steps, stop_when, memory, tracer, price)`. `await run(prompt)` returns a `RunResult` that includes the sub-agents' usage. |
| `SubAgent` | `SubAgent(name, description, agent)`. |
| `delegation_tool` | Wraps a `SubAgent` as a `delegate_to_<name>` tool. |

## MCP

| Name | Description |
| --- | --- |
| `StdioMCPClient` | Spawns an MCP server over stdio: `await start()`, `await tools()`, `await call_tool(name, arguments)`, `await close()`. |
| `MCPTool` | A `Tool` whose schema comes from the server and whose calls go to it. |
| `MCPError` | Protocol or server failure. |

## Evaluation

| Name | Description |
| --- | --- |
| `EvalTask` | `EvalTask(name, prompt, build, checks)`; `build` returns a fresh `Agent`. |
| `EvalSuite` | `add(task)`; `await run()` returns an `EvalReport`. |
| `EvalReport` | `suite`, `results`, `passed`, `pass_rate`, `usage`, `cost` and `render()` for a text table. |
| `TaskResult` | Per task: `name`, `passed`, `failures`, `error`, `steps`, `usage`, `cost`, `duration`. |
| `Check` | `Check(description, test)`, a predicate on a `RunResult`. Built-ins live in `agentloop.evals`: `output_contains`, `output_equals`, `output_matches`, `called_tool`, `did_not_call_tool`, `max_steps`. |

## Version

`agentloop.__version__` holds the package version.
