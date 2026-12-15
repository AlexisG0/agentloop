"""Token usage and cost accounting."""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, Field


class Usage(BaseModel):
    """Tokens consumed by one or more model calls."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens."""
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )

    @classmethod
    def sum(cls, items: Iterable[Usage]) -> Usage:
        """Add up several usages; an empty iterable gives zero usage."""
        total = cls()
        for item in items:
            total = total + item
        return total


class Price(BaseModel):
    """Price of a model in currency units per million tokens."""

    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)

    def cost(self, usage: Usage) -> float:
        """Cost of ``usage`` at this price."""
        return (
            usage.input_tokens * self.input_per_mtok + usage.output_tokens * self.output_per_mtok
        ) / 1_000_000
