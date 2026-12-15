"""Tools built from typed Python functions, and the registry that holds them."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable
from typing import Any, get_type_hints, overload

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from agentloop.messages import ToolCall, ToolResult


class ToolError(Exception):
    """Raised for registry problems such as duplicate or unknown tools."""


def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into a summary and per-argument descriptions."""
    if not doc:
        return "", {}
    summary: list[str] = []
    params: dict[str, str] = {}
    section: str | None = None
    current: str | None = None
    indent: int | None = None
    for line in inspect.cleandoc(doc).splitlines():
        stripped = line.strip()
        if re.fullmatch(r"(Args|Arguments|Parameters):", stripped):
            section, current = "args", None
        elif re.fullmatch(r"[A-Z][A-Za-z ]*:", stripped):
            section, current = "other", None
        elif section == "args":
            m = re.match(r"(\w+)(?:\s*\([^)]*\))?:\s*(.*)", stripped)
            width = len(line) - len(line.lstrip())
            if indent is None and m:
                indent = width
            if m and width == indent:
                current = m.group(1)
                params[current] = m.group(2)
            elif current and stripped:
                params[current] += " " + stripped
        elif section is None:
            summary.append(stripped)
    return " ".join(s for s in summary if s), params


class Tool:
    """A callable exposed to the model, with a JSON schema derived from its signature."""

    requires_approval = False

    def __init__(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        requires_approval: bool = False,
    ) -> None:
        self.func = func
        self.requires_approval = requires_approval
        self.name = name or func.__name__
        summary, param_docs = _parse_docstring(func.__doc__)
        self.description = description or summary
        self.args_model = self._build_model(func, param_docs)

    def _build_model(self, func: Callable[..., Any], param_docs: dict[str, str]) -> type[BaseModel]:
        hints = get_type_hints(func)
        fields: dict[str, Any] = {}
        for pname, param in inspect.signature(func).parameters.items():
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                raise ToolError(f"{self.name}: *args/**kwargs are not supported")
            if pname not in hints:
                raise ToolError(f"{self.name}: parameter '{pname}' needs a type hint")
            default = ... if param.default is param.empty else param.default
            fields[pname] = (hints[pname], Field(default, description=param_docs.get(pname)))
        return create_model(f"{self.name}_args", __config__=ConfigDict(extra="forbid"), **fields)

    @property
    def parameters(self) -> dict[str, Any]:
        """JSON schema of the tool arguments, without pydantic's title noise."""
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        return schema

    def spec(self) -> dict[str, Any]:
        """Provider-neutral description of the tool."""
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    async def run(self, arguments: dict[str, Any]) -> Any:
        """Validate ``arguments`` and call the function, awaiting it if it is async."""
        parsed = self.args_model.model_validate(arguments)
        kwargs = {k: getattr(parsed, k) for k in type(parsed).model_fields}
        result = self.func(**kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result


@overload
def tool(func: Callable[..., Any], /) -> Tool: ...
@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
) -> Callable[[Callable[..., Any]], Tool]: ...
def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
) -> Tool | Callable[[Callable[..., Any]], Tool]:
    """Decorator turning a typed function into a Tool. Usable bare or with arguments.

    ``requires_approval=True`` marks a sensitive tool: an agent only runs it
    after its ``approve`` callback accepts the call.
    """

    def wrap(f: Callable[..., Any]) -> Tool:
        return Tool(f, name=name, description=description, requires_approval=requires_approval)

    return wrap(func) if func is not None else wrap


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    try:
        return json.dumps(value)
    except TypeError:
        return str(value)


class ToolRegistry:
    """Holds tools by name and executes model tool calls safely."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.register(t)

    def register(self, t: Tool) -> Tool:
        """Add a tool; raises ``ToolError`` if the name is taken."""
        if t.name in self._tools:
            raise ToolError(f"tool '{t.name}' is already registered")
        self._tools[t.name] = t
        return t

    def get(self, name: str) -> Tool:
        """Look a tool up by name; raises ``ToolError`` if unknown."""
        try:
            return self._tools[name]
        except KeyError:
            raise ToolError(f"unknown tool '{name}'") from None

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def specs(self) -> list[dict[str, Any]]:
        """Provider-neutral specs of every registered tool."""
        return [t.spec() for t in self._tools.values()]

    async def execute(self, call: ToolCall) -> ToolResult:
        """Run a call. Unknown tools, bad arguments and tool exceptions become error results."""

        def fail(msg: str) -> ToolResult:
            return ToolResult(tool_call_id=call.id, name=call.name, content=msg, is_error=True)

        if call.name not in self._tools:
            known = ", ".join(self._tools) or "none"
            return fail(f"Unknown tool '{call.name}'. Available tools: {known}")
        try:
            value = await self._tools[call.name].run(call.arguments)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors()
            )
            return fail(f"Invalid arguments for '{call.name}': {problems}")
        except Exception as exc:
            return fail(f"Tool '{call.name}' failed: {type(exc).__name__}: {exc}")
        return ToolResult(tool_call_id=call.id, name=call.name, content=_stringify(value))
