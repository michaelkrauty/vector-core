import asyncio
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from vector_core.embeddings import cache as cache_module
from vector_core.embeddings.client import EmbeddingClient
from vector_core.utils.sqlite import SQLiteConfig


async def test_query_cache_reads_protect_lru_entry() -> None:
    client = EmbeddingClient(dim=2, global_concurrency=0)
    client._cache_max_size = 2
    client.embed_single = AsyncMock(side_effect=lambda text, **kw: [float(ord(text)), 1.0])
    try:
        for text in ("a", "b", "a", "c", "a", "b"):
            await client.embed_single_cached(text)
        assert [call.args[0] for call in client.embed_single.await_args_list] == [
            "a",
            "b",
            "c",
            "b",
        ]
    finally:
        await client.close()


async def test_same_query_shares_request_and_other_query_proceeds() -> None:
    client = EmbeddingClient(dim=2, global_concurrency=0)
    started = asyncio.Event()
    release = asyncio.Event()
    calls: list[str] = []

    async def embed(text: str, **kwargs: object) -> list[float]:
        calls.append(text)
        if text == "a":
            started.set()
            await release.wait()
        return [1.0, 2.0]

    client.embed_single = embed
    first = asyncio.create_task(client.embed_single_cached("a"))
    second = None
    try:
        await started.wait()
        second = asyncio.create_task(client.embed_single_cached("a"))
        assert await asyncio.wait_for(client.embed_single_cached("b"), 10) == [1.0, 2.0]
        release.set()
        assert await asyncio.gather(first, second) == [[1.0, 2.0], [1.0, 2.0]]
        assert calls.count("a") == 1
        assert not client._query_locks
    finally:
        release.set()
        if second is not None:
            await asyncio.gather(first, second, return_exceptions=True)
        await client.close()


async def test_same_query_shares_request_while_dimension_is_detected(tmp_path: Path) -> None:
    client = EmbeddingClient(
        dim=0, global_concurrency=0, cache_namespace="n", cache_path=tmp_path / "cache.db"
    )
    storing, release = asyncio.Event(), asyncio.Event()
    calls: list[str] = []

    async def embed(text: str, **kwargs: object) -> list[float]:
        calls.append(text)
        client.dim = 2
        return [1.0, 2.0]

    async def store(*args: object, **kwargs: object) -> None:
        storing.set()
        await release.wait()

    client.embed_single = embed
    client._store_vectors = store
    try:
        first = asyncio.create_task(client.embed_single_cached("a"))
        await asyncio.wait_for(storing.wait(), 10)
        second = asyncio.create_task(client.embed_single_cached("a"))
        await asyncio.sleep(0)
        release.set()
        assert await asyncio.gather(first, second) == [[1.0, 2.0]] * 2
        assert calls == ["a"]
    finally:
        await client.close()


@pytest.mark.parametrize("cancel", [False, True])
async def test_failed_or_cancelled_leader_releases_key(cancel: bool) -> None:
    client = EmbeddingClient(dim=2, global_concurrency=0)
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def embed(text: str, **kwargs: object) -> list[float]:
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
            raise ValueError("failed")
        return [1.0, 2.0]

    client.embed_single = embed
    leader = asyncio.create_task(client.embed_single_cached("a"))
    try:
        await started.wait()
        follower = asyncio.create_task(client.embed_single_cached("a"))
        if cancel:
            leader.cancel()
        else:
            release.set()
        with pytest.raises(asyncio.CancelledError if cancel else ValueError):
            await leader
        assert await asyncio.wait_for(follower, 10) == [1.0, 2.0]
        assert calls == 2
    finally:
        release.set()
        await client.close()


async def test_query_cache_persists_hashed_keys(tmp_path: Path) -> None:
    path = tmp_path / "cache.db"
    first = EmbeddingClient(model="m", dim=2, cache_namespace="n", cache_path=path)
    first.embed_single = AsyncMock(return_value=[1.0, 2.0])
    await first.embed_single_cached("private query", role="query")
    await first.close()
    second = EmbeddingClient(model="m", dim=2, cache_namespace="n", cache_path=path)
    second.embed_single = AsyncMock(side_effect=AssertionError("cache miss"))
    try:
        assert await second.embed_single_cached("private query", role="query") == [1.0, 2.0]
    finally:
        await second.close()
    assert all(b"private query" not in p.read_bytes() for p in tmp_path.iterdir() if p.is_file())


@pytest.mark.parametrize("change", ["role", "instruction", "model", "prefix"])
async def test_query_identity_separates_memory_and_disk(tmp_path: Path, change: str) -> None:
    path = tmp_path / "cache.db"

    def make(model: str = "m", prefix: str = "") -> EmbeddingClient:
        return EmbeddingClient(
            model=model,
            dim=2,
            global_concurrency=0,
            cache_namespace="n",
            cache_path=path,
            query_prefix=prefix,
        )

    first = make()
    other = make(
        model="other" if change == "model" else "m", prefix="prefix" if change == "prefix" else ""
    )
    first.embed_single = AsyncMock(return_value=[1.0, 2.0])
    other.embed_single = AsyncMock(return_value=[3.0, 4.0])
    role = "document" if change == "role" else "query"
    instruction = "other" if change == "instruction" else None
    target = first if change in ("role", "instruction") else other
    if target is first:
        first.embed_single = AsyncMock(side_effect=[[1.0, 2.0], [3.0, 4.0]])
    try:
        assert await first.embed_single_cached("q", role="query") == [1.0, 2.0]
        assert await target.embed_single_cached("q", role=role, instruction=instruction) == [
            3.0,
            4.0,
        ]
        assert await first.embed_single_cached("q", role="query") == [1.0, 2.0]
        assert await target.embed_single_cached("q", role=role, instruction=instruction) == [
            3.0,
            4.0,
        ]
    finally:
        await first.close()
        await other.close()
    reader = make(
        model="other" if change == "model" else "m", prefix="prefix" if change == "prefix" else ""
    )
    reader.embed_single = AsyncMock(side_effect=AssertionError("cache miss"))
    try:
        assert await reader.embed_single_cached("q", role=role, instruction=instruction) == [
            3.0,
            4.0,
        ]
    finally:
        await reader.close()


async def test_query_cache_never_waits_for_sqlite_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache_module, "SQLiteConfig", lambda: SQLiteConfig(busy_timeout_ms=60_000))
    path = tmp_path / "cache.db"
    client = EmbeddingClient(dim=2, global_concurrency=0, cache_namespace="n", cache_path=path)
    client.embed_single = AsyncMock(return_value=[1.0, 2.0])
    await client.embed_single_cached("stored", role="query")
    client._query_cache.clear()
    writer = sqlite3.connect(path)
    writer.execute("BEGIN IMMEDIATE")
    try:
        assert await asyncio.wait_for(client.embed_single_cached("stored", role="query"), 20) == [
            1.0,
            2.0,
        ]
        assert await asyncio.wait_for(client.embed_single_cached("new", role="query"), 20) == [
            1.0,
            2.0,
        ]
    finally:
        writer.rollback()
        writer.close()
        await client.close()
    reader = EmbeddingClient(dim=2, global_concurrency=0, cache_namespace="n", cache_path=path)
    reader.embed_single = AsyncMock(return_value=[3.0, 4.0])
    try:
        assert await reader.embed_single_cached("new", role="query") == [3.0, 4.0]
    finally:
        await reader.close()
