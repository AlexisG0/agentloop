import pytest

from agentloop import (
    HashEmbedder,
    InMemoryVectorMemory,
    ToolCall,
    ToolRegistry,
    VectorMemory,
    memory_tools,
)
from agentloop.vector import cosine


def test_cosine() -> None:
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == 0.0
    assert cosine([0, 0], [1, 1]) == 0.0
    with pytest.raises(ValueError):
        cosine([1], [1, 2])


async def test_hash_embedder_is_deterministic() -> None:
    e = HashEmbedder(16)
    a, b = await e.embed(["Hello world", "hello WORLD"])
    assert a == b and len(a) == 16


async def test_search_ranks_by_similarity() -> None:
    mem = InMemoryVectorMemory(HashEmbedder())
    assert isinstance(mem, VectorMemory)
    await mem.add("the cat sat on the mat")
    await mem.add("stock markets fell sharply today")
    hits = await mem.search("where did the cat sit", k=2)
    assert hits[0].record.text == "the cat sat on the mat"
    assert hits[0].score > hits[1].score


async def test_metadata_filter_k_and_delete() -> None:
    mem = InMemoryVectorMemory(HashEmbedder())
    a = await mem.add("alpha note", {"user": "a"})
    await mem.add("alpha note too", {"user": "b"})
    hits = await mem.search("alpha", k=5, where={"user": "b"})
    assert [h.record.metadata["user"] for h in hits] == ["b"]
    assert len(await mem.search("alpha", k=1)) == 1
    assert await mem.search("alpha", k=0) == []
    assert await mem.delete(a) is True
    assert await mem.delete(a) is False
    assert len(mem) == 1


async def test_memory_tools_roundtrip() -> None:
    mem = InMemoryVectorMemory(HashEmbedder())
    registry = ToolRegistry(memory_tools(mem))
    r = await registry.execute(
        ToolCall(id="1", name="remember", arguments={"text": "the sky is blue"})
    )
    assert r.content == "stored"
    r = await registry.execute(ToolCall(id="2", name="recall", arguments={"query": "sky color"}))
    assert "the sky is blue" in r.content
    empty = ToolRegistry(memory_tools(InMemoryVectorMemory(HashEmbedder())))
    r = await empty.execute(ToolCall(id="3", name="recall", arguments={"query": "x"}))
    assert r.content == "nothing found"
