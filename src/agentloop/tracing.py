"""Tracing: nested spans for runs, steps and tool calls, with pluggable exporters."""

from __future__ import annotations

import contextvars
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field
from rich.console import Console
from rich.tree import Tree

SpanStatus = Literal["ok", "error"]

_current_span: contextvars.ContextVar[Span | None] = contextvars.ContextVar(
    "agentloop_current_span", default=None
)


class Span(BaseModel):
    """One timed unit of work. ``kind`` is e.g. ``run``, ``step`` or ``tool``."""

    id: str
    trace_id: str
    parent_id: str | None = None
    name: str
    kind: str = "span"
    start: float
    end: float | None = None
    status: SpanStatus = "ok"
    error: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration(self) -> float | None:
        """Elapsed seconds, or ``None`` while the span is still open."""
        return None if self.end is None else self.end - self.start


class SpanExporter(Protocol):
    """Anything that can receive finished spans."""

    def export(self, span: Span) -> None:
        """Called once for every span when it finishes."""
        ...


class InMemoryExporter:
    """Keeps finished spans in a list; handy in tests and notebooks."""

    def __init__(self) -> None:
        self.spans: list[Span] = []

    def export(self, span: Span) -> None:
        """Store the span."""
        self.spans.append(span)


class JsonlExporter:
    """Appends one JSON object per finished span to a file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def export(self, span: Span) -> None:
        """Append the span as one JSON line."""
        with self.path.open("a", encoding="utf-8") as f:
            f.write(span.model_dump_json() + "\n")


def read_jsonl(path: str | Path) -> list[Span]:
    """Load spans written by ``JsonlExporter``."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [Span.model_validate_json(line) for line in lines if line.strip()]


class Tracer:
    """Creates spans and hands finished ones to its exporters.

    Parenting follows the current context, so nested ``with tracer.span(...)``
    blocks (also across ``await``) build a tree without passing spans around.
    """

    def __init__(
        self,
        exporters: list[SpanExporter] | None = None,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.exporters: list[SpanExporter] = list(exporters or [])
        self._clock = clock

    @contextmanager
    def span(self, name: str, kind: str = "span", **attributes: Any) -> Iterator[Span]:
        """Open a span as a child of the current one; errors mark it and propagate."""
        parent = _current_span.get()
        span = Span(
            id=uuid.uuid4().hex[:16],
            trace_id=parent.trace_id if parent else uuid.uuid4().hex,
            parent_id=parent.id if parent else None,
            name=name,
            kind=kind,
            start=self._clock(),
            attributes=dict(attributes),
        )
        token = _current_span.set(span)
        try:
            yield span
        except BaseException as exc:
            span.status = "error"
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            _current_span.reset(token)
            span.end = self._clock()
            for exporter in self.exporters:
                exporter.export(span)


def render_trace(spans: list[Span], console: Console | None = None) -> None:
    """Print finished spans as a tree, one tree per root span."""
    console = console or Console()
    by_parent: dict[str | None, list[Span]] = {}
    ids = {s.id for s in spans}
    for s in sorted(spans, key=lambda s: s.start):
        key = s.parent_id if s.parent_id in ids else None
        by_parent.setdefault(key, []).append(s)

    def label(s: Span) -> str:
        dur = f" {s.duration * 1000:.1f}ms" if s.duration is not None else ""
        mark = "[green]ok[/]" if s.status == "ok" else f"[red]error: {s.error}[/]"
        return f"[bold]{s.kind}[/] {s.name}{dur} {mark}"

    def add(node: Tree, parent: Span) -> None:
        for child in by_parent.get(parent.id, []):
            add(node.add(label(child)), child)

    for root in by_parent.get(None, []):
        tree = Tree(label(root))
        add(tree, root)
        console.print(tree)


class ConsoleExporter:
    """Prints a run's span tree once its root span has finished."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()
        self._buffer: list[Span] = []

    def export(self, span: Span) -> None:
        """Buffer the span and render the tree when a root span arrives."""
        self._buffer.append(span)
        if span.parent_id is None:
            render_trace(self._buffer, self.console)
            self._buffer = []
