"""Qdrant maintenance behavior."""

import asyncio
from collections.abc import Coroutine
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client.models import (
    PayloadSchemaType,
    PointStruct,
    TextIndexParams,
    TextIndexType,
    TokenizerType,
)

from vector_core.storage.qdrant import QdrantConnectionError, QdrantStorage


async def test_failed_upsert_stops_other_batches_before_returning() -> None:
    started, stopped, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def upsert(collection: str, batch: list[PointStruct]) -> None:
        if batch[0].id == 1:
            await started.wait()
            raise OSError("write failed")
        started.set()
        try:
            await release.wait()
        finally:
            await asyncio.sleep(0)
            stopped.set()

    storage = QdrantStorage()
    storage._get_client = AsyncMock(return_value=SimpleNamespace(upsert=upsert))
    points = [PointStruct(id=i, vector=[1.0]) for i in (1, 2)]
    try:
        with pytest.raises(OSError, match="write failed"):
            await storage.upsert_batch("items", points, batch_size=1, concurrency=2, max_retries=1)
        assert stopped.is_set()
    finally:
        release.set()


@pytest.mark.parametrize("repeat", [False, True])
async def test_cancelled_upsert_drains_each_batch_once(repeat: bool) -> None:
    started, cleaning, release, cleaned = (asyncio.Event() for _ in range(4))

    async def upsert(collection: str, batch: list[PointStruct]) -> None:
        if batch[0].id == 1:
            await asyncio.Event().wait()  # This batch stops immediately on cancellation.
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            cleaned.set()

    storage = QdrantStorage()
    storage._get_client = AsyncMock(return_value=SimpleNamespace(upsert=upsert))
    points = [PointStruct(id=i, vector=[1.0]) for i in (1, 2)]
    task = asyncio.create_task(storage.upsert_batch("items", points, batch_size=1, concurrency=2))
    try:
        async with asyncio.timeout(5):
            await started.wait()
            task.cancel()
            await cleaning.wait()
            await asyncio.sleep(0)  # Let the first batch report cancellation to the parent.
            if repeat:
                task.cancel()
                await asyncio.sleep(0)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert cleaned.is_set()
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("fails", [False, True])
async def test_concurrent_get_client_shares_one_health_check(fails: bool) -> None:
    async def probe() -> None:
        await asyncio.sleep(0)  # All callers arrive before the first check completes.
        if fails:
            raise OSError("unavailable")

    storage = QdrantStorage(health_check_interval=0)
    old = storage._client = AsyncMock()
    old.get_collections.side_effect = probe
    new = AsyncMock()
    storage._new_client = MagicMock(return_value=new)
    try:
        clients = await asyncio.gather(*(storage.get_client() for _ in range(8)))
        old.get_collections.assert_awaited_once()
        new.get_collections.assert_not_awaited()
        assert storage._new_client.call_count == int(fails)
        assert all(c is (new if fails else old) for c in clients)
    finally:
        await storage.close()


@pytest.mark.parametrize("fails", [False, True])
async def test_late_probe_does_not_mark_or_replace_another_client(fails: bool) -> None:
    storage = QdrantStorage(health_check_interval=0)
    old = storage._client = AsyncMock()
    new = AsyncMock()
    storage._new_client = MagicMock(return_value=new)

    async def probe() -> None:
        await storage._reconnect()
        if fails:
            raise OSError("old connection failed")

    old.get_collections.side_effect = probe
    try:
        assert await storage.get_client() is new
        storage._new_client.assert_called_once()
        assert not storage.is_healthy
    finally:
        await storage.close()


async def test_close_during_health_check_does_not_return_a_missing_client() -> None:
    storage = QdrantStorage(health_check_interval=0)
    client = storage._client = AsyncMock()
    client.get_collections.side_effect = storage.close
    with pytest.raises(QdrantConnectionError, match="closed"):
        await storage.get_client()
    assert not storage.is_healthy
    assert storage._client is None


def test_reopening_in_a_new_loop_allows_concurrent_health_checks() -> None:
    storage = QdrantStorage(health_check_interval=0)

    async def probe() -> None:
        await asyncio.sleep(0)

    async def use_storage() -> None:
        client = AsyncMock()
        client.get_collections.side_effect = probe
        storage._new_client = MagicMock(return_value=client)
        try:
            clients = await asyncio.gather(storage.get_client(), storage.get_client())
            assert clients == [client, client]
            client.get_collections.assert_awaited_once()
        finally:
            await storage.close()

    asyncio.run(use_storage())
    asyncio.run(use_storage())


async def test_indexes_read_once_and_create_only_changed_or_missing():
    client = AsyncMock()
    word = TextIndexParams(type=TextIndexType.TEXT, tokenizer=TokenizerType.WORD)
    prefix = TextIndexParams(type=TextIndexType.TEXT, tokenizer=TokenizerType.PREFIX)
    client.get_collection.return_value = SimpleNamespace(
        payload_schema={
            "same": SimpleNamespace(params=None, data_type=PayloadSchemaType.KEYWORD),
            "type_changed": SimpleNamespace(params=None, data_type=PayloadSchemaType.FLOAT),
            "params_same": SimpleNamespace(params=word, data_type=PayloadSchemaType.TEXT),
            "params_changed": SimpleNamespace(params=prefix, data_type=PayloadSchemaType.TEXT),
        }
    )
    storage = QdrantStorage()
    storage._get_client = AsyncMock(return_value=client)
    await storage.ensure_payload_indexes(
        "items",
        [
            ("same", PayloadSchemaType.KEYWORD),
            ("type_changed", PayloadSchemaType.KEYWORD),
            ("params_same", word),
            ("params_changed", word),
            ("missing", PayloadSchemaType.FLOAT),
        ],
    )
    client.get_collection.assert_awaited_once_with("items")
    assert [
        (c.kwargs["field_name"], c.kwargs["field_schema"])
        for c in client.create_payload_index.await_args_list
    ] == [
        ("type_changed", PayloadSchemaType.KEYWORD),
        ("params_changed", word),
        ("missing", PayloadSchemaType.FLOAT),
    ]


@pytest.mark.parametrize("close_fails", [False, True])
async def test_reconnect_retires_old_client_after_transport_timeout(
    monkeypatch: pytest.MonkeyPatch, close_fails: bool
):
    entered, release = asyncio.Event(), asyncio.Event()
    delays = []

    async def time_out(awaitable: Coroutine[Any, Any, bool], delay: float) -> None:
        awaitable.close()
        delays.append(delay)
        entered.set()
        await release.wait()
        raise TimeoutError

    monkeypatch.setattr("vector_core.storage.qdrant.asyncio.wait_for", time_out)
    old = AsyncMock()
    if close_fails:
        old.close.side_effect = RuntimeError("close failed")
    new = AsyncMock()
    storage = QdrantStorage(timeout=17)
    storage._client = old
    storage._new_client = MagicMock(return_value=new)
    await storage._reconnect()
    async with asyncio.timeout(10):
        await entered.wait()
    assert storage._client is new
    assert delays == [17]
    old.close.assert_not_awaited()
    tasks = list(storage._retiring)
    release.set()
    await asyncio.gather(*tasks)
    old.close.assert_awaited_once()
