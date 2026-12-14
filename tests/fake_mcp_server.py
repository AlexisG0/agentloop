"""A tiny stdio MCP server used by the tests. No dependencies, no network."""

import json
import sys
from typing import Any

TOOLS = [
    {
        "name": "add",
        "description": "Add two integers.",
        "inputSchema": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
    {"name": "boom", "description": "Always fails.", "inputSchema": {"type": "object"}},
]


def reply(
    msg_id: int, result: dict[str, Any] | None = None, error: dict[str, Any] | None = None
) -> None:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    print(json.dumps(msg), flush=True)


for raw in sys.stdin:
    msg = json.loads(raw)
    method, msg_id = msg.get("method"), msg.get("id")
    if msg_id is None:
        continue  # notification
    if method == "initialize":
        print("not json: stray log line", flush=True)
        reply(msg_id, {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}})
    elif method == "tools/list":
        reply(msg_id, {"tools": TOOLS})
    elif method == "tools/call":
        name, args = msg["params"]["name"], msg["params"]["arguments"]
        if name == "add":
            text = str(args["a"] + args["b"])
            reply(msg_id, {"content": [{"type": "text", "text": text}]})
        elif name == "boom":
            reply(msg_id, {"content": [{"type": "text", "text": "kaput"}], "isError": True})
        else:
            reply(msg_id, error={"code": -32602, "message": f"unknown tool {name}"})
    else:
        reply(msg_id, error={"code": -32601, "message": "method not found"})
