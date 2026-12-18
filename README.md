# agentloop

A small, readable agent framework: typed tools, planning, memory, tracing and MCP support.

The goal is a minimal but solid way to build LLM agents without magic. Everything is
plain Python you can read in an afternoon.

> Status: v0.1.0, the first release. Tools, the agent loop, structured outputs, memory,
> tracing, the planner/executor, multi-agent supervision, a stdio MCP client, human
> approval, cost accounting, parallel tool calls, runnable examples, an evaluation
> harness and the docs are in place. See the [changelog](CHANGELOG.md).

Documentation: [architecture overview](docs/architecture.md) (with diagrams) and
[API reference](docs/api.md).

Every Python snippet below is run by the test suite (`tests/test_readme.py`).

## Quickstart

```sh
uv sync
```

The core ships no vendor SDK: a model is anything with an async `complete(messages, tools)`
method (see [Models](#models)). This example uses the scripted fake, so it runs offline:

```python
import asyncio

from agentloop import Agent, Message, ScriptedModel, ToolCall, ToolRegistry, tool


@tool
def shout(text: str) -> str:
    """Upper-case a string.

    Args:
        text: The text to shout.
    """
    return text.upper()


model = ScriptedModel(
    [
        Message.assistant(tool_calls=[ToolCall(id="1", name="shout", arguments={"text": "hi"})]),
        Message.assistant("It says HI."),
    ]
)
result = asyncio.run(Agent(model, ToolRegistry([shout])).run("Shout hi"))
print(result.output)  # It says HI.
```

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

`OpenAICompatibleClient` talks to any chat completions endpoint (OpenAI, vLLM, Ollama, ...) with tool calling and usage reporting. `OpenAICompatibleClient.from_env()` reads `AGENTLOOP_MODEL`, `AGENTLOOP_BASE_URL` and `AGENTLOOP_API_KEY`; HTTP and parsing failures surface as `ModelError`. Pass an `httpx.MockTransport` to try it without a network:

```python
import asyncio
import httpx
from agentloop import Message, OpenAICompatibleClient


def handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": "Hello!"}}]})


client = OpenAICompatibleClient("my-model", transport=httpx.MockTransport(handler))
print(asyncio.run(client.complete([Message.user("hi")])).content)  # Hello!
```

## Agent loop

`Agent` ties a model and a tool registry together. Each step it asks the model for the next message; tool calls are executed and fed back (tool errors become results the model can react to) until the model answers without calling a tool. `max_steps` bounds the loop and raises `MaxStepsError` (carrying the conversation) when exceeded; `ModelError` from the client propagates; `stop_when` receives a `RunState` after each tool step and can end the run early.

```python
import asyncio
from agentloop import Agent, Message, ScriptedModel, ToolCall, ToolRegistry, tool


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


model = ScriptedModel(
    [
        Message.assistant(tool_calls=[ToolCall(id="1", name="add", arguments={"a": 2, "b": 3})]),
        Message.assistant("2 + 3 = 5"),
    ]
)
result = asyncio.run(Agent(model, ToolRegistry([add]), max_steps=5).run("What is 2+3?"))
print(result.output, result.steps)  # 2 + 3 = 5 2
```

## Tracing

Pass a `Tracer` to `Agent` to record nested spans: one `run` span, a `step` span per loop iteration, and `model` and `tool` spans inside each step. Failed tool calls and exceptions mark their span as `error`. Finished spans go to exporters: `InMemoryExporter`, `JsonlExporter` (one JSON object per line, load back with `read_jsonl`) and `ConsoleExporter`, which prints the span tree with rich once the run ends. Without a tracer nothing is exported.

```python
import asyncio
from agentloop import Agent, ConsoleExporter, JsonlExporter, Message, ScriptedModel, Tracer

tracer = Tracer([JsonlExporter("trace.jsonl"), ConsoleExporter()])
agent = Agent(ScriptedModel([Message.assistant("hello")]), tracer=tracer)
asyncio.run(agent.run("hi"))
```

## Structured outputs

`structured` asks the model for a JSON object matching a pydantic model. If
the reply is not valid JSON or fails validation, the error is sent back and the
model tries again, up to `max_retries` extra times.

```python
import asyncio

from pydantic import BaseModel
from agentloop import Message, ScriptedModel, structured


class City(BaseModel):
    name: str
    population: int


model = ScriptedModel(
    [
        Message.assistant("Lima"),  # not JSON: the error is fed back
        Message.assistant('{"name": "Lima", "population": 9700000}'),
    ]
)
result = asyncio.run(structured(model, [Message.user("Largest city in Peru?")], City))
print(result.value, result.attempts)  # name='Lima' population=9700000 2
```

When the budget runs out it raises `StructuredOutputError` (with the full
message history and the last validation error).

## Short-term memory

`ConversationWindow` keeps a conversation inside a token budget. It always keeps the system messages and everything from the latest user message on, drops the oldest turns first, and never separates a tool call from its results. An optional async `summarizer` condenses the dropped turns into one system message (cached, extended only when more turns fall out). Pass it to `Agent(memory=...)`: the model sees the windowed view while `RunResult.messages` keeps the full history. The default counter is a rough 4-characters-per-token estimate; supply `count_tokens` for exact numbers.

```python
from agentloop import Agent, ConversationWindow, Message, ScriptedModel


async def summarize(dropped: list[Message]) -> str:
    return f"{len(dropped)} earlier messages"


window = ConversationWindow(max_tokens=2000, summarizer=summarize)
agent = Agent(ScriptedModel([Message.assistant("hi")]), memory=window)
```

## Long-term memory

`VectorMemory` is a small protocol (`add`, `search`, `delete`) for recalling texts by similarity. `InMemoryVectorMemory` implements it with brute-force cosine search and takes any async `Embedder`. `HashEmbedder` is a deterministic bag-of-words embedder for tests and offline demos (it is not semantic). `memory_tools(memory)` returns `remember` and `recall` tools for an agent.

```python
import asyncio

from agentloop import HashEmbedder, InMemoryVectorMemory, ToolRegistry, memory_tools


async def demo() -> None:
    memory = InMemoryVectorMemory(HashEmbedder())
    await memory.add("the deploy key rotates monthly", {"topic": "ops"})
    hits = await memory.search("when does the key rotate", k=1, where={"topic": "ops"})
    print(hits[0].record.text, hits[0].score)


asyncio.run(demo())
registry = ToolRegistry(memory_tools(InMemoryVectorMemory(HashEmbedder())))
```

## Built-in tools

`agentloop.builtin` has factories that return configured tools:

- `calculator()`: evaluates arithmetic through a whitelist-based AST walker (no `eval`).
- `file_reader(root)`: reads text files below `root`; `..`, absolute paths and symlinks pointing outside are refused.
- `http_fetch(allowed_domains)`: HTTP GET limited to the listed domains and their subdomains. Redirects are followed by hand so every hop is checked. Pass `client=` to inject an `httpx.AsyncClient` (tests use `httpx.MockTransport`).
- `python_runner(timeout=10)`: runs a snippet with `python -I` in a scratch directory and kills it on timeout. This is process isolation, not a security sandbox; run it in a container if you don't trust the model.

Output of all tools is truncated to a configurable size, and failures come back to the model as error results.

```python
from agentloop import ToolRegistry
from agentloop.builtin import calculator, file_reader, http_fetch, python_runner

registry = ToolRegistry(
    [calculator(), file_reader("."), http_fetch(["python.org"]), python_runner(timeout=5)]
)
```

## Planner / executor

`Planner` asks a model for a structured `Plan` (a list of step descriptions, via `structured()`). `PlanExecutor` runs each step with an `Agent`, feeding it the goal and the outputs of finished steps. If a step fails (the agent raises an `AgentError`, e.g. it runs out of steps) the planner is called again with the progress so far and plans only the remainder. After `max_replans` re-plans a `PlanError` carries the outcomes. Model errors are not step failures and propagate. Plans, re-plans and steps show up as spans in the tracer.

```python
import asyncio

from agentloop import Agent, Message, PlanExecutor, Planner, ScriptedModel

planner_model = ScriptedModel([Message.assistant('{"steps": ["Look up both cities"]}')])
agent = Agent(ScriptedModel([Message.assistant("Lima is larger than Quito.")]))
executor = PlanExecutor(Planner(planner_model), agent, max_replans=2)
result = asyncio.run(executor.run("Compare the populations of Lima and Quito"))
print(result.output, result.replans)  # Lima is larger than Quito. 0
```

## Multi-agent

`Supervisor` is an agent whose tools are other agents. Each `SubAgent` (name, description, `Agent`) becomes a `delegate_to_<name>` tool taking a `task` string; the description is what the supervisor's model uses to choose. Sub-agents start with a fresh conversation, so the task must be self-contained. If a sub-agent raises an `AgentError`, the supervisor sees it as a tool error and can retry or pick someone else. When the supervisor has a tracer it is shared with the sub-agents, so their runs nest under the delegating tool span.

```python
import asyncio

from agentloop import Agent, Message, ScriptedModel, SubAgent, Supervisor, ToolCall

researcher = Agent(ScriptedModel([Message.assistant("Quito has about 2.8M people.")]))
call = ToolCall(id="1", name="delegate_to_researcher", arguments={"task": "Population of Quito?"})
boss_model = ScriptedModel(
    [Message.assistant(tool_calls=[call]), Message.assistant("Quito: ~2.8M people.")]
)
boss = Supervisor(boss_model, [SubAgent("researcher", "Looks up facts.", researcher)])
print(asyncio.run(boss.run("How big is Quito?")).output)  # Quito: ~2.8M people.
```

## MCP client

`StdioMCPClient` launches an MCP server as a subprocess and speaks JSON-RPC to it over stdin/stdout (`initialize`, `tools/list`, `tools/call`). `await client.tools()` returns ordinary `Tool`s that use the schema published by the server, so they register with any `Agent`. If the server marks a result as an error it surfaces as a failed tool call; protocol problems, a missing executable or a server that exits raise `MCPError`. Only stdio and tools are supported for now. The client is an async context manager that stops the server on exit.

```python
import asyncio
import sys

from agentloop import Agent, Message, ScriptedModel, StdioMCPClient, ToolCall, ToolRegistry

# A throwaway server: answers initialize, tools/list and tools/call, one JSON line each.
SERVER = """
import json, sys
tool = {"name": "shout", "description": "Upper-case text.",
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    method = msg["method"]
    if method == "tools/list":
        result = {"tools": [tool]}
    elif method == "tools/call":
        text = msg["params"]["arguments"]["text"].upper()
        result = {"content": [{"type": "text", "text": text}]}
    else:
        result = {"capabilities": {}}
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
"""


async def main() -> None:
    async with StdioMCPClient([sys.executable, "-c", SERVER]) as client:
        call = ToolCall(id="1", name="shout", arguments={"text": "hello"})
        model = ScriptedModel([Message.assistant(tool_calls=[call]), Message.assistant("HELLO!")])
        agent = Agent(model, ToolRegistry(await client.tools()))
        print((await agent.run("Shout hello")).output)  # HELLO!


asyncio.run(main())
```

## Parallel tool calls

When a model reply requests several tools, they run concurrently with
`asyncio.gather`. Results are appended in the order of the calls, each tool
span is a child of its step, and one failing tool does not affect the others.
Cap the fan-out with `Agent(..., max_concurrency=4)`. Approval prompts are
still asked one at a time. Pass `tool_timeout=30` to cancel any tool that runs
longer than that many seconds; the model gets an error tool result instead.

```python
import asyncio

from agentloop import Agent, Message, ScriptedModel, ToolCall, ToolRegistry, tool


@tool
async def slow_double(n: int) -> int:
    """Double a number.

    Args:
        n: The number to double.
    """
    await asyncio.sleep(0.01)
    return n * 2


calls = [ToolCall(id=str(n), name="slow_double", arguments={"n": n}) for n in (1, 2, 3)]
model = ScriptedModel([Message.assistant(tool_calls=calls), Message.assistant("Done.")])
agent = Agent(model, ToolRegistry([slow_double]), max_concurrency=2)
result = asyncio.run(agent.run("Double 1, 2 and 3"))
print([m.content for m in result.messages if m.role == "tool"])  # ['2', '4', '6']
```

## Human approval

Mark a sensitive tool with `@tool(requires_approval=True)` and give the agent an async `approve(call)` callback. The tool only runs if the callback returns `True`; a denial (or a missing callback) comes back to the model as an error tool result, so it can explain or choose another path. Each decision is traced as an `approval` span.

```python
import asyncio

from agentloop import Agent, Message, ScriptedModel, ToolCall, ToolRegistry, tool


@tool(requires_approval=True)
def delete_file(path: str) -> str:
    """Delete a file.

    Args:
        path: file to delete
    """
    return f"deleted {path}"


async def approve(call: ToolCall) -> bool:
    return False  # ask a human here


async def main() -> None:
    call = ToolCall(id="1", name="delete_file", arguments={"path": "a.txt"})
    model = ScriptedModel([Message.assistant(tool_calls=[call]), Message.assistant("Skipped.")])
    agent = Agent(model, ToolRegistry([delete_file]), approve=approve)
    result = await agent.run("clean up")
    print(result.messages[2].content)  # The user denied permission to run 'delete_file'


asyncio.run(main())
```

## Token and cost accounting

Model clients report tokens by setting `usage` on the assistant message they return. `Agent.run` sums them into `RunResult.usage`. Pass a `Price` (currency per million tokens) to also get `RunResult.cost`; without one, `cost` stays `None`. Totals are recorded on the `agent.run` span too.

`Supervisor.run` and `PlanExecutor.run` roll up what their sub-agents, steps and planner calls spent: `usage` on the result is the grand total, and `cost` adds up the costs of every agent that has a `Price`. Tokens of a step that fails with an `AgentError` are not counted.

```python
import asyncio

from agentloop import Agent, Message, Price, ScriptedModel, Usage


async def main() -> None:
    reply = Message.assistant("Hello!")
    reply.usage = Usage(input_tokens=1_000, output_tokens=500)
    agent = Agent(ScriptedModel([reply]), price=Price(input_per_mtok=3, output_per_mtok=15))
    result = await agent.run("hi")
    print(result.usage.total_tokens)  # 1500
    print(f"{result.cost:.4f}")  # 0.0105


asyncio.run(main())
```

## Evaluation

An `EvalSuite` runs tasks and scores them. A task is a prompt, a `build` function that returns a fresh `Agent` (so a scripted model is consumed once per run) and a list of checks. The report gives a pass rate plus steps, tokens and cost per task. A run that raises (model error, max steps) fails that task and the suite carries on.

Built-in checks live in `agentloop.evals`: `output_contains`, `output_equals`, `output_matches`, `called_tool`, `did_not_call_tool` and `max_steps`. A custom one is `Check("description", lambda result: ...)`.

```python
import asyncio

from agentloop import Agent, EvalSuite, EvalTask, Message, ScriptedModel
from agentloop.evals import max_steps, output_contains


def build(answer: str) -> Agent:
    return Agent(ScriptedModel([Message.assistant(answer)]))


suite = EvalSuite(
    "greetings",
    [
        EvalTask("polite", "Say hello", lambda: build("Hello there!"), [output_contains("hello")]),
        EvalTask(
            "rude", "Say hello", lambda: build("Go away"), [output_contains("hello"), max_steps(1)]
        ),
    ],
)
report = asyncio.run(suite.run())
print(report.render())
print(report.pass_rate)  # 0.5
```

## Examples

The `examples/` folder has three small agents and an eval suite that scores one of them. Each runs offline on a scripted
model by default and is covered by `tests/test_examples.py`.

| Example | What it shows |
| --- | --- |
| `research_assistant.py` | Searching a folder of notes, reading one with the sandboxed file reader, citing it |
| `sql_agent.py` | Schema inspection and read-only queries over SQLite |
| `file_organizer.py` | Sorting a folder, with human approval before every move |
| `eval_research.py` | An eval suite scoring the research assistant, one passing task and one caught regression |

```bash
uv run python examples/sql_agent.py "Which customer spent the most?"
```

To use a real model, set `AGENTLOOP_BASE_URL`, `AGENTLOOP_API_KEY` and
`AGENTLOOP_MODEL` (see `.env.example`). Any OpenAI-compatible chat completions
endpoint works; the client lives in `examples/_common.py`, not in the core.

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
