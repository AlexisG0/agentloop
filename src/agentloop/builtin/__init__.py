"""Ready-made tools. Each factory returns a configured :class:`~agentloop.tools.Tool`."""

from agentloop.builtin.calculator import calculator
from agentloop.builtin.files import file_reader

__all__ = ["calculator", "file_reader"]
