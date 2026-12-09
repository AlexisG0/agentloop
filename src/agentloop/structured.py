"""Structured outputs: ask for a pydantic model, validate, retry with feedback."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, ValidationError

from agentloop.messages import Message
from agentloop.models import ModelClient

_FENCE = re.compile(r"^```[a-zA-Z0-9]*\s*\n(.*?)\n?```\s*$", re.DOTALL)


class StructuredOutputError(Exception):
    """The model never produced a valid answer within the retry budget."""

    def __init__(self, message: str, messages: list[Message], last_error: str) -> None:
        super().__init__(message)
        self.messages = messages
        self.last_error = last_error


class StructuredResult[T: BaseModel](BaseModel):
    """A validated value plus how it was obtained."""

    value: T
    attempts: int
    messages: list[Message]


def schema_instruction(schema: type[BaseModel]) -> str:
    """System prompt asking for a single JSON object matching ``schema``."""
    spec = json.dumps(schema.model_json_schema(), indent=2)
    return (
        "Reply with a single JSON object that matches this JSON schema. "
        "Output only the JSON, with no commentary.\n" + spec
    )


def _extract_json(text: str) -> str:
    text = text.strip()
    match = _FENCE.match(text)
    return match.group(1).strip() if match else text


def _describe(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors(include_url=False, include_input=False):
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        lines.append(f"- {loc}: {err['msg']}")
    return "\n".join(lines)


async def structured[T: BaseModel](
    model: ModelClient,
    messages: list[Message],
    schema: type[T],
    *,
    max_retries: int = 2,
) -> StructuredResult[T]:
    """Get a ``schema`` instance from ``model``.

    On invalid JSON or a validation failure the error is sent back to the model
    and the call is repeated, up to ``max_retries`` extra times. ``ModelError``
    from the client passes through untouched.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")
    history = [Message.system(schema_instruction(schema)), *messages]
    last_error = ""
    for attempt in range(1, max_retries + 2):
        reply = await model.complete(history)
        history.append(reply)
        try:
            value = schema.model_validate_json(_extract_json(reply.content))
        except ValidationError as exc:
            last_error = _describe(exc)
            history.append(
                Message.user(
                    "Your reply was not valid. Fix these problems and answer again "
                    "with only the JSON object:\n" + last_error
                )
            )
            continue
        return StructuredResult[T](value=value, attempts=attempt, messages=history)
    raise StructuredOutputError(
        f"no valid answer after {max_retries + 1} attempt(s):\n{last_error}",
        history,
        last_error,
    )
