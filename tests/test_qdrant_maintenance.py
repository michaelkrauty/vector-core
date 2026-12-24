"""Qdrant maintenance behavior."""

import asyncio
from collections.abc import Coroutine
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client.models import PayloadSchemaType, TextIndexParams, TextIndexType, TokenizerType

from vector_core.storage.qdrant import QdrantStorage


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
