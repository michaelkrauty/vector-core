import asyncio
import json
import sqlite3
import threading
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from vector_core.embeddings.cache import EmbeddingCache
from vector_core.embeddings.client import EmbeddingClient, EmbeddingInputRejectedError
from vector_core.embeddings.media import MultimodalInput, TextPart


async def test_failed_batch_cancels_and_joins_siblings(tmp_path: Path) -> None:
    client = EmbeddingClient(dim=2, batch_size=1, concurrency=2, global_concurrency=0)
    started = asyncio.Event()
    ended = asyncio.Event()

    async def embed(texts: list[str]) -> list[list[float]]:
        if texts == ["a"]:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                ended.set()
        await started.wait()
        raise ValueError("batch failed")

    client._embed_prepared_batch = embed
    try:
        with pytest.raises(ValueError, match="batch failed"):
            await client.embed_all(["a", "b"])
        assert ended.is_set()
    finally:
        await client.close()


async def test_cancelled_batch_waits_for_each_request_to_unwind() -> None:
    client = EmbeddingClient(dim=2, batch_size=1, concurrency=2, global_concurrency=0)
    started, cleaning, release, finished = (asyncio.Event() for _ in range(4))

    async def embed(texts: list[str]) -> list[list[float]]:
        if texts == ["a"]:
            await asyncio.Event().wait()
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            finished.set()
        return []

    client._embed_prepared_batch = embed
    task = asyncio.create_task(client.embed_all(["a", "b"]))
    try:
        async with asyncio.timeout(10):
            await started.wait()
            task.cancel()
            await cleaning.wait()
            await asyncio.sleep(0)
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert finished.is_set()
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await client.close()


@pytest.mark.parametrize("mode", ["fixed", "discovered", "multimodal"])
async def test_completed_batches_survive_failure_across_clients(tmp_path: Path, mode: str) -> None:
    path = tmp_path / "cache.db"
    calls: list[str] = []
    failing = True

    async def handler(request: httpx.Request) -> httpx.Response:
        item = json.loads(request.content)["input"][0]
        text = item["content"][0]["text"] if isinstance(item, dict) else item
        calls.append(text)
        if text == "c" and failing:
            return httpx.Response(400, text="bad input")
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 2.0]}]})

    def make_client(dim: int) -> EmbeddingClient:
        client = EmbeddingClient(
            base_url="http://example.test",
            model="m",
            dim=dim,
            batch_size=1,
            concurrency=1,
            global_concurrency=0,
            cache_namespace="n",
            cache_path=path,
            supported_modalities=("text", "image"),
        )
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return client

    items = [MultimodalInput((TextPart(text),)) for text in ("a", "b", "c")]
    first = make_client(0 if mode == "discovered" else 2)
    try:
        with pytest.raises(EmbeddingInputRejectedError):
            if mode == "multimodal":
                await first.embed_multimodal_cached(items)
            else:
                await first.embed_all(["a", "b", "c"])
    finally:
        await first.close()
    failing = False
    second = make_client(2)
    try:
        if mode == "multimodal":
            result = await second.embed_multimodal_cached(items)
        else:
            result = await second.embed_all(["a", "b", "c"])
        assert result == [[1.0, 2.0]] * 3
        assert calls == ["a", "b", "c", "c"]
    finally:
        await second.close()


async def test_failed_sibling_waits_for_completed_batch_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()
    failed = asyncio.Event()
    original = EmbeddingCache.set_many

    def hold(cache: EmbeddingCache, *args: object, **kwargs: object) -> None:
        entered.set()
        if not release.wait(10):
            raise RuntimeError("store was not released")
        original(cache, *args, **kwargs)

    monkeypatch.setattr(EmbeddingCache, "set_many", hold)
    client = EmbeddingClient(
        model="m",
        dim=2,
        batch_size=1,
        concurrency=2,
        global_concurrency=0,
        cache_namespace="n",
        cache_path=tmp_path / "cache.db",
    )

    async def embed(texts: list[str]) -> list[list[float]]:
        if texts == ["a"]:
            return [[1.0, 2.0]]
        assert await asyncio.to_thread(entered.wait, 5)
        failed.set()
        raise ValueError("failed")

    client._embed_prepared_batch = embed
    task = asyncio.create_task(client.embed_all(["a", "b"]))
    try:
        await asyncio.wait_for(failed.wait(), 5)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(ValueError, match="failed"):
            await task
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await client.close()
    cache = EmbeddingCache(tmp_path / "cache.db")
    try:
        assert len(cache.get_many([client._persistent_cache_key("a")], expected_dim=2)) == 1
    finally:
        cache.close()


async def test_closing_the_client_leaves_the_cache_open_for_a_running_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storing = threading.Event()
    release = threading.Event()
    original = EmbeddingCache._maybe_evict_combined

    def hold(cache: EmbeddingCache, connection: sqlite3.Connection) -> None:
        storing.set()
        assert release.wait(10)
        original(cache, connection)

    monkeypatch.setattr(EmbeddingCache, "_maybe_evict_combined", hold)
    client = EmbeddingClient(
        model="m",
        dim=2,
        global_concurrency=0,
        cache_namespace="n",
        cache_path=tmp_path / "cache.db",
    )
    client._embed_prepared_batch = AsyncMock(return_value=[[1.0, 2.0]])
    embedding = asyncio.create_task(client.embed_all(["a"]))
    try:
        assert await asyncio.to_thread(storing.wait, 10)
        cache = client._embedding_cache
        await client.close()
        release.set()
        assert await embedding == [[1.0, 2.0]]
    finally:
        release.set()
    assert not cache._all_conns
    monkeypatch.undo()
    with EmbeddingCache(tmp_path / "cache.db") as reopened:
        assert reopened.stats()["entries"] == 1


async def test_caller_cancellation_joins_requests_and_keeps_completed_batch(tmp_path: Path) -> None:
    client = EmbeddingClient(
        model="m",
        dim=2,
        batch_size=1,
        concurrency=2,
        global_concurrency=0,
        cache_namespace="n",
        cache_path=tmp_path / "cache.db",
    )
    running = asyncio.Event()
    completed = asyncio.Event()
    ended = asyncio.Event()

    async def embed(texts: list[str]) -> list[list[float]]:
        if texts == ["a"]:
            return [[1.0, 2.0]]
        running.set()
        try:
            await asyncio.Event().wait()
        finally:
            ended.set()
        return []

    client._embed_prepared_batch = embed
    task = asyncio.create_task(client.embed_all(["a", "b"], progress_cb=lambda *_: completed.set()))
    try:
        await asyncio.wait_for(asyncio.gather(running.wait(), completed.wait()), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ended.is_set()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await client.close()
    cache = EmbeddingCache(tmp_path / "cache.db")
    try:
        assert len(cache.get_many([client._persistent_cache_key("a")], expected_dim=2)) == 1
    finally:
        cache.close()


async def test_cache_write_failure_does_not_fail_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("disk failure")

    monkeypatch.setattr(EmbeddingCache, "set_many", fail)
    client = EmbeddingClient(
        dim=2, global_concurrency=0, cache_namespace="n", cache_path=tmp_path / "cache.db"
    )
    client._embed_prepared_batch = AsyncMock(return_value=[[1.0, 2.0]])
    try:
        assert await client.embed_all(["a"]) == [[1.0, 2.0]]
    finally:
        await client.close()
