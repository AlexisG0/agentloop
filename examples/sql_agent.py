"""SQL agent: explores a SQLite schema and answers questions with read-only queries.

Run: ``uv run python examples/sql_agent.py "Which customer spent the most?"``
"""

from __future__ import annotations

import asyncio
import sqlite3
import sys

from _common import model_from_env

from agentloop import Agent, Message, ModelClient, ToolCall, ToolError, ToolRegistry, tool

SYSTEM = "You answer questions about a SQLite database. Inspect the schema, then run SELECTs."


def seed_demo(conn: sqlite3.Connection) -> None:
    """Create a tiny customers/orders database."""
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL);
        INSERT INTO customers VALUES (1, 'Ada'), (2, 'Grace');
        INSERT INTO orders VALUES (1, 1, 30.0), (2, 2, 75.5), (3, 2, 20.0);
        """
    )


def sql_tools(conn: sqlite3.Connection, *, max_rows: int = 50) -> ToolRegistry:
    """Schema and query tools. The connection is switched to read-only mode."""
    conn.execute("PRAGMA query_only = ON")

    @tool
    def list_tables() -> str:
        """List the tables with their CREATE statements."""
        rows = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table'").fetchall()
        return "\n".join(r[0] for r in rows if r[0]) or "no tables"

    @tool
    def run_query(sql: str) -> str:
        """Run one read-only SQL statement and return the rows as tab-separated text.

        Args:
            sql: A single SELECT statement.
        """
        if not sql.lstrip().lower().startswith(("select", "with")):
            raise ToolError("only SELECT queries are allowed")
        try:
            cursor = conn.execute(sql)
            rows = cursor.fetchmany(max_rows + 1)
        except sqlite3.Error as exc:
            raise ToolError(f"sql error: {exc}") from exc
        header = "\t".join(d[0] for d in cursor.description or [])
        lines = ["\t".join(str(v) for v in row) for row in rows[:max_rows]]
        if len(rows) > max_rows:
            lines.append(f"[truncated at {max_rows} rows]")
        return "\n".join([header, *lines])

    return ToolRegistry([list_tables, run_query])


def build_agent(model: ModelClient, conn: sqlite3.Connection) -> Agent:
    """Wire the model to the SQL tools."""
    return Agent(model, sql_tools(conn), system_prompt=SYSTEM, max_steps=8)


def demo_script() -> list[Message]:
    """The scripted conversation used when no real model is configured."""
    query = (
        "SELECT c.name, SUM(o.amount) AS total FROM orders o JOIN customers c "
        "ON c.id = o.customer_id GROUP BY c.id ORDER BY total DESC LIMIT 1"
    )
    return [
        Message.assistant(tool_calls=[ToolCall(id="1", name="list_tables")]),
        Message.assistant(
            tool_calls=[ToolCall(id="2", name="run_query", arguments={"sql": query})]
        ),
        Message.assistant("Grace spent the most: 95.5 in total."),
    ]


async def main(question: str) -> str:
    """Answer ``question`` against the demo database."""
    conn = sqlite3.connect(":memory:")
    seed_demo(conn)
    result = await build_agent(model_from_env(demo_script()), conn).run(question)
    return result.output


if __name__ == "__main__":
    print(asyncio.run(main(" ".join(sys.argv[1:]) or "Which customer spent the most?")))
