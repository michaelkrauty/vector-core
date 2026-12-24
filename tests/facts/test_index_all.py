from unittest.mock import AsyncMock, MagicMock

import pytest

from vector_core.errors import CircuitBreakerOpenError, EmbeddingUnavailableError
from vector_core.facts.database import FactStore
from vector_core.facts.indexer import FactIndexer


@pytest.mark.parametrize(
    "error", [CircuitBreakerOpenError("service", 1), EmbeddingUnavailableError("service", 1)]
)
async def test_outage_aborts_remaining_facts(tmp_path, error: Exception) -> None:
    store = FactStore(tmp_path / "facts.db")
    try:
        for i in range(3):
            store.create(f"subject{i}", "rel", "object")
        indexer = FactIndexer(store, MagicMock(), MagicMock(), MagicMock())
        indexer._ensure_global_vocab = AsyncMock()
        indexer._scan_stored_facts = AsyncMock(return_value={})
        indexer._index_fact = AsyncMock(side_effect=error)
        indexer._retire_unwritten = AsyncMock()
        result = await indexer._index_all("collection")
        assert result["failed"] == 3
        assert result["indexed"] == 0
        indexer._index_fact.assert_awaited_once()
    finally:
        store.close()


async def test_bad_fact_does_not_stop_others(tmp_path) -> None:
    store = FactStore(tmp_path / "facts.db")
    try:
        for i in range(3):
            store.create(f"subject{i}", "rel", "object")
        indexer = FactIndexer(store, MagicMock(), MagicMock(), MagicMock())
        indexer._ensure_global_vocab = AsyncMock()
        indexer._scan_stored_facts = AsyncMock(return_value={})
        indexer._index_fact = AsyncMock(side_effect=[ValueError("bad fact"), set(), set()])
        indexer._retire_unwritten = AsyncMock()
        result = await indexer._index_all("collection")
        assert (result["total"], result["indexed"], result["failed"]) == (3, 2, 1)
        assert indexer._index_fact.await_count == 3
    finally:
        store.close()


async def test_incremental_reindexes_changed_stamp_and_skips_unchanged(tmp_path) -> None:
    store = FactStore(tmp_path / "facts.db")
    try:
        changed = store.create("changed", "rel", "object")
        unchanged = store.create("unchanged", "rel", "object")
        indexer = FactIndexer(store, MagicMock(), MagicMock(), MagicMock())
        indexer._ensure_global_vocab = AsyncMock()

        async def scan(collection, modified):
            modified.update(
                {str(changed.id): "old", str(unchanged.id): unchanged.modified.isoformat()}
            )
            return {str(changed.id): set(), str(unchanged.id): set()}

        indexer._scan_stored_facts = AsyncMock(side_effect=scan)
        indexer._index_fact = AsyncMock()
        indexer._retire_unwritten = AsyncMock()
        result = await indexer._index_all("collection")
        assert (result["indexed"], result["failed"]) == (1, 0)
        assert indexer._index_fact.await_args.args[0].id == changed.id
    finally:
        store.close()
