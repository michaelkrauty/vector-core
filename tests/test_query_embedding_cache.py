import asyncio
import sqlite3
import threading
from pathlib import Path
from traceback import walk_tb
from unittest.mock import AsyncMock

import pytest

from vector_core.embeddings import cache as cache_module
from vector_core.embeddings.client import EmbeddingClient, EmbeddingInputRejectedError
from vector_core.errors import EmbeddingUnavailableError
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


async def test_query_results_cannot_change_the_cached_vector() -> None:
    async with EmbeddingClient(dim=2) as client:
        client.embed_single = AsyncMock(return_value=[1.0, 2.0])
        first = await client.embed_single_cached("a")
        first.clear()
        second = await client.embed_single_cached("a")
        assert second == [1.0, 2.0]
        second[0] = float("nan")
        assert await client.embed_single_cached("a") == [1.0, 2.0]
        client.embed_single.assert_awaited_once()


async def test_waiters_share_one_outage_but_not_cancellation_or_later_requests() -> None:
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def embed(text: str, **kwargs: object) -> list[float]:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        raise EmbeddingUnavailableError("http://example.test", 0)

    async with EmbeddingClient(dim=2, query_retry_timeout=5) as client:
        client.embed_single = embed
        leader = asyncio.create_task(client.embed_single_cached("a", role="query"))
        await started.wait()
        waiters = [
            asyncio.create_task(client.embed_single_cached("a", role="query", retry_timeout=5))
            for _ in range(8)
        ]
        await asyncio.sleep(0)
        cancelled = waiters.pop()
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        release.set()
        results = await asyncio.gather(leader, *waiters, return_exceptions=True)
        assert all(isinstance(error, EmbeddingUnavailableError) for error in results)
        assert calls == 1
        client.embed_single = AsyncMock(return_value=[1.0, 2.0])
        assert await client.embed_single_cached("a", role="query") == [1.0, 2.0]
        client.embed_single.assert_awaited_once()


@pytest.mark.parametrize(
    "failure",
    [
        EmbeddingUnavailableError("http://example.test", 5, "retry later"),
        EmbeddingInputRejectedError(400, "bad input"),
    ],
)
async def test_shared_request_errors_isolate_tracebacks_and_notes(failure: Exception) -> None:
    attributes = vars(failure).copy()
    cause = RuntimeError("backend failure")

    async def embed(*args: object, **kwargs: object) -> list[float]:
        await asyncio.sleep(0)  # Let all callers join the request.
        failure.add_note("backend")
        raise failure from cause

    async def request(index: int) -> Exception:
        with pytest.raises(type(failure)) as caught:
            await client.embed_single_cached("a", role="query")
        caught.value.add_note(str(index))
        return caught.value

    async with EmbeddingClient(dim=2) as client:
        client.embed_single = AsyncMock(side_effect=embed)
        errors = await asyncio.gather(*(request(i) for i in range(100)))
        client.embed_single.assert_awaited_once()
        assert len({id(error) for error in errors}) == len(errors)
        for i, error in enumerate(errors):
            assert error.args == failure.args
            assert error.__cause__ is cause
            assert error.__notes__ == ["backend", str(i)]
            assert all(getattr(error, name) == value for name, value in attributes.items())
            frames = [frame.f_code for frame, _ in walk_tb(error.__traceback__)]
            assert frames.count(request.__code__) == 1


async def test_short_retry_budget_does_not_queue_behind_a_longer_one() -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def embed(text: str, *, role: str, retry_timeout: float = 600) -> list[float]:
        if retry_timeout:
            started.set()
            await release.wait()
        return [1.0, 2.0]

    async with EmbeddingClient(dim=2, document_retry_timeout=600) as client:
        client.embed_single = embed
        leader = asyncio.create_task(client.embed_single_cached("a"))
        try:
            await started.wait()
            async with asyncio.timeout(1):
                assert await client.embed_single_cached("a", retry_timeout=0) == [1.0, 2.0]
        finally:
            release.set()
            await leader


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
        assert not client._query_flights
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


@pytest.mark.parametrize("cancel", [False, True])
async def test_slow_query_write_does_not_block_another_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    entered, release = threading.Event(), threading.Event()
    storing = asyncio.Event()
    async with EmbeddingClient(dim=2, cache_namespace="n", cache_path=tmp_path / "db") as client:
        client.embed_single = AsyncMock(return_value=[1.0, 2.0])
        cache = await client._get_embedding_cache()
        assert cache is not None
        evict = cache._maybe_evict_combined
        store = client._store_vectors

        def hold(connection: sqlite3.Connection) -> None:
            entered.set()
            assert release.wait(10)
            evict(connection)

        async def signal_store(*args: object, **kwargs: object) -> None:
            storing.set()
            await store(*args, **kwargs)

        monkeypatch.setattr(cache, "_maybe_evict_combined", hold)
        first = asyncio.create_task(client.embed_single_cached("a", role="query"))
        tasks = [first]
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            client._store_vectors = signal_store
            second = asyncio.create_task(client.embed_single_cached("b", role="query"))
            tasks.append(second)
            async with asyncio.timeout(5):
                await storing.wait()
            if cancel:
                assert second.cancel()
            done, _ = await asyncio.wait([second], timeout=2)
            assert second in done
            if cancel:
                assert second.cancelled()
            else:
                assert second.result() == [1.0, 2.0]
            assert not first.done()
        finally:
            release.set()
            await asyncio.gather(*tasks, return_exceptions=True)
        assert first.result() == [1.0, 2.0]
        assert not client._persistent_cache_failed
        assert cache.stats()["entries"] == 1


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


@pytest.mark.parametrize("dim", [0, 2])
async def test_query_batches_skip_a_busy_cache_writer_but_not_each_other(
    tmp_path: Path, dim: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache_module, "SQLiteConfig", lambda: SQLiteConfig(busy_timeout_ms=50))
    path = tmp_path / "cache.db"
    async with EmbeddingClient(
        dim=dim, batch_size=1, cache_namespace="n", cache_path=path
    ) as client:
        async def embed(texts: list[str]) -> list[list[float]]:
            client.dim = 2
            return [[1.0, 2.0] for _ in texts]

        client._embed_prepared_batch = embed
        cache = await client._get_embedding_cache()
        assert cache is not None
        writer = sqlite3.connect(path)
        try:
            writer.execute("BEGIN IMMEDIATE")
            assert await client.embed_all(["a"], role="query") == [[1.0, 2.0]]
        finally:
            writer.rollback()
            writer.close()
        assert not client._persistent_cache_failed
        assert cache.stats()["entries"] == 0
        await client.embed_all(["a", "b", "c", "d"], role="query")
        assert cache.stats()["entries"] == 4
