"""Keep the docs in step with the code."""

import re
from pathlib import Path

import agentloop

DOCS = Path(__file__).resolve().parent.parent / "docs"


def test_api_reference_covers_public_names() -> None:
    text = (DOCS / "api.md").read_text()
    missing = [n for n in agentloop.__all__ if not n.startswith("__") and f"`{n}`" not in text]
    assert missing == []


def test_api_reference_covers_builtin_tools() -> None:
    from agentloop import builtin

    text = (DOCS / "api.md").read_text()
    assert [n for n in builtin.__all__ if f"`{n}(" not in text] == []


def test_architecture_mermaid_blocks_are_present_and_closed() -> None:
    text = (DOCS / "architecture.md").read_text()
    blocks = re.findall(r"```mermaid\n(.*?)```", text, re.S)
    assert len(blocks) >= 8
    kinds = ("flowchart", "sequenceDiagram")
    assert all(b.lstrip().startswith(kinds) for b in blocks)


def test_readme_links_to_docs() -> None:
    readme = (DOCS.parent / "README.md").read_text()
    assert "docs/architecture.md" in readme
    assert "docs/api.md" in readme
