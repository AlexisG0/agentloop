# Architecture

agentloop is a handful of small modules that compose through plain Python
objects and two protocols (`ModelClient`, `SpanExporter`). There is no hidden
global state: everything an agent does is visible in the conversation it
returns and in the spans it emits.

## Module map

```mermaid
flowchart LR
    subgraph core
        messages[messages.py<br/>Message, ToolCall, ToolResult]
        tools[tools.py<br/>Tool, ToolRegistry, @tool]
        models[models.py<br/>ModelClient, ScriptedModel]
        agent[agent.py<br/>Agent]
    end
    subgraph extras
        structured[structured.py]
        memory[memory.py<br/>ConversationWindow]
        vector[vector.py<br/>VectorMemory]
        tracing[tracing.py]
        usage[usage.py]
    end
    subgraph orchestration
        planner[planner.py<br/>Planner, PlanExecutor]
        supervisor[supervisor.py<br/>Supervisor]
        evals[evals.py<br/>EvalSuite]
    end
    mcp[mcp.py<br/>StdioMCPClient]
    builtin[builtin/<br/>calculator, files, http, python]

    agent --> messages
    agent --> tools
    agent --> models
    agent --> memory
    agent --> tracing
    agent --> usage
    structured --> models
    planner --> structured
    planner --> agent
    supervisor --> agent
    evals --> agent
    mcp --> tools
    builtin --> tools
    vector --> tools
```

Everything under *orchestration* is built on `Agent`; nothing in the core
imports from it.

## The agent loop

`Agent.run` repeats one step until the model answers without calling a tool.

```mermaid
flowchart TD
    start([run prompt]) --> fit[fit conversation<br/>into the memory window]
    fit --> complete[model.complete]
    complete --> calls{tool calls<br/>in reply?}
    calls -- no --> done([RunResult: output, steps, usage, cost])
    calls -- yes --> approve{requires<br/>approval?}
    approve -- yes --> ask[ask approve callback]
    ask -- denied or raised --> errres[error tool result]
    ask -- allowed --> exec
    approve -- no --> exec[run calls concurrently]
    exec --> results[append tool results<br/>in call order]
    errres --> results
    results --> stop{stop_when<br/>or max_steps?}
    stop -- stop_when --> done
    stop -- max_steps --> fail([MaxStepsError])
    stop -- continue --> fit
```

Error surfaces are deliberate:

| Failure | What happens |
| --- | --- |
| A tool raises, or the arguments are invalid | Becomes an error `ToolResult`; the model can recover |
| Approval denied, missing or the approver raises | Tool is not run; error `ToolResult` |
| `ModelError` from the client | Propagates unchanged |
| More than `max_steps` steps | `MaxStepsError`, carrying the conversation |

## Tools

A `Tool` wraps a function. Its JSON schema is built from the type hints and the
Google-style docstring, using a pydantic model with `extra="forbid"`, and the
same model validates the arguments at call time.

```mermaid
flowchart LR
    f["def add(a: int, b: int)"] --> t[Tool]
    t --> m[pydantic args model]
    m --> spec[JSON schema sent to the model]
    call[ToolCall from the model] --> reg[ToolRegistry.execute]
    reg --> v[validate with args model]
    v --> run[Tool.run]
    run --> res[ToolResult]
```

Tools come from four places and are all the same type to the agent: functions
decorated with `@tool`, the built-ins, `MCPTool` instances discovered through
`StdioMCPClient`, and delegation or memory tools (`delegation_tool`,
`memory_tools`).

## Memory

* **Short-term**: `ConversationWindow` trims the conversation to a token
  budget before each model call. System messages and the latest user turn are
  always kept, a tool call is never split from its results, and dropped turns
  can be folded into a running summary by a `summarizer` hook.
* **Long-term**: `VectorMemory` is a protocol (`add`, `search`, `delete`) with
  an in-memory implementation and an `Embedder` protocol. `memory_tools` exposes
  it to an agent as `remember` and `recall`.

```mermaid
flowchart LR
    conv[full conversation] --> win[ConversationWindow.fit]
    win --> sum{over budget?}
    sum -- no --> out[sent to model]
    sum -- yes --> drop[drop oldest turns]
    drop --> summarizer[summarizer hook]
    summarizer --> out
    agent[Agent] <-- remember / recall --> vm[(VectorMemory)]
```

## Tracing

A `Tracer` produces nested `Span`s (`agent.run` > `step N` > `model.complete`, approvals and tool calls)
and hands each finished span to its exporters. The span tree is the same
whether the work was done by one agent, a supervisor or a plan executor,
because they share a tracer.

```mermaid
flowchart TD
    run[agent.run] --> s1[step 1]
    run --> s2[step 2]
    s1 --> t1[tool: search]
    s1 --> t2[tool: read_file]
    s2 --> answer[final reply]
    run -. finished spans .-> ex{{SpanExporter}}
    ex --> mem[InMemoryExporter]
    ex --> jsonl[JsonlExporter]
    ex --> con[ConsoleExporter / render_trace]
```

## Planner and executor

`Planner` asks the model for a `Plan` through `structured()`, so a malformed
plan is retried with the validation error. `PlanExecutor` runs each step on an
`Agent`. When a step fails with an `AgentError`, the planner is called again
with the progress so far and plans only what is left, up to `max_replans`
times, then `PlanError` is raised.

```mermaid
flowchart TD
    goal([goal]) --> plan[Planner.plan]
    plan --> next[run next step with Agent]
    next --> ok{step ok?}
    ok -- yes --> more{steps left?}
    more -- yes --> next
    more -- no --> done([PlanResult])
    ok -- no --> budget{replans left?}
    budget -- yes --> replan[plan with history] --> next
    budget -- no --> err([PlanError])
```

## Supervisor

A `Supervisor` is an `Agent` whose tools are other agents. Each `SubAgent` is
registered as `delegate_to_<name>` with its description. A failing sub-agent
comes back to the supervisor as an error result, so it can retry or pick
someone else. Token usage and cost of all delegations are added to the
supervisor's result.

```mermaid
sequenceDiagram
    participant U as caller
    participant S as Supervisor model
    participant R as researcher
    participant W as writer
    U->>S: prompt
    S->>R: delegate_to_researcher(task)
    R-->>S: findings
    S->>W: delegate_to_writer(task)
    W-->>S: draft
    S-->>U: RunResult (usage = own + sub-agents)
```

## Usage and cost

Every model reply carries a `Usage`. `Agent` sums them into
`RunResult.usage`, and when given a `Price` also computes `RunResult.cost`.
`Supervisor` and `PlanExecutor` add the usage of the agents they drive.

## Evaluation

An `EvalTask` has a prompt, a `build` function that returns a fresh agent, and
a list of `Check`s on the `RunResult`. `EvalSuite.run` runs every task and
returns an `EvalReport` with the pass rate and steps, tokens and cost per task.

```mermaid
flowchart LR
    suite[EvalSuite] --> task[EvalTask]
    task --> build[build a fresh Agent]
    build --> run[Agent.run prompt]
    run --> checks[Check functions]
    checks --> tr[TaskResult]
    tr --> report[EvalReport: pass rate, usage, cost]
```

## Providers

`ModelClient` is a one-method protocol (`complete(messages, tools)` returning a
`Message`). The library ships `ScriptedModel`, which replays a list of replies
and drives every test. A real provider is a small class implementing the same
method; `examples/_common.py` has one for OpenAI-compatible endpoints.
