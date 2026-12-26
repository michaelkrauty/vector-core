"""Migration build windows and live catch-up behavior."""

import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct, SparseVector

from vector_core import cli, cli_commands
from vector_core.embeddings.client import EmbeddingClient
from vector_core.settings import settings
from vector_core.storage import EmbeddingMigrationError
from vector_core.storage import embedding_migration as migration
from vector_core.storage.qdrant import QdrantStorage


@pytest.fixture
async def storage(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "cache_dir", tmp_path)
    store = QdrantStorage(url="http://isolated.invalid", embedding_dim=2)
    store._client = AsyncQdrantClient(location=":memory:")
    await store.create_collection("corpus", dense_dim=2)
    yield store
    await store.close()


def point(index: int) -> PointStruct:
    return PointStruct(
        id=index,
        vector={"dense": [1.0, 0.0], "sparse": SparseVector(indices=[index], values=[1.0])},
        payload={"content": f"source {index}"},
    )


def embedder() -> EmbeddingClient:
    client = EmbeddingClient(model="new", dim=3, batch_size=2, concurrency=2)
    client.embed_single = AsyncMock(return_value=[1.0, 0.0, 0.0])
    client.embed_all = AsyncMock(side_effect=lambda texts, **kw: [[1.0, 0.0, 0.0] for _ in texts])
    return client


async def text(payload: dict) -> str:
    return payload["content"]


async def seed(storage: QdrantStorage, count: int) -> None:
    client = await storage.get_client()
    await client.upsert("corpus", [point(i) for i in range(1, count + 1)], wait=True)


@pytest.mark.parametrize(("override", "sizes"), [(None, [4, 4, 1]), (3, [3, 3, 3])])
async def test_copy_window_size(storage: QdrantStorage, override: int | None, sizes: list[int]):
    await seed(storage, 9)
    client = embedder()
    await migration.run_embedding_migration(
        storage, "corpus", client, text, build_only=True, copy_batch_points=override
    )
    assert [len(call.args[0]) for call in client.embed_all.await_args_list] == sizes


async def test_unchanged_source_stops_catch_up_after_empty_pass(
    storage: QdrantStorage, monkeypatch
):
    await seed(storage, 1)
    original = migration._copy_points
    copy = AsyncMock(wraps=original)
    monkeypatch.setattr(migration, "_copy_points", copy)
    await migration.run_embedding_migration(storage, "corpus", embedder(), text)
    assert [call.kwargs["live"] for call in copy.await_args_list] == [True, True, False]


async def test_changed_sources_catch_up_before_lock_and_stop_at_three_passes(
    storage: QdrantStorage, monkeypatch
):
    await seed(storage, 1)
    raw = await storage.get_client()
    original = migration._copy_points
    passes = []

    async def copy(*args, **kwargs):
        result = await original(*args, **kwargs)
        passes.append((kwargs["live"], result.embedded))
        if kwargs["live"]:
            await raw.upsert("corpus", [point(len(passes) + 1)], wait=True)
        return result

    monkeypatch.setattr(migration, "_copy_points", copy)
    await migration.run_embedding_migration(storage, "corpus", embedder(), text)
    assert passes == [(True, 1), (True, 1), (True, 1), (True, 1), (False, 1)]


async def test_indexes_are_built_before_collection_lock(storage: QdrantStorage, monkeypatch):
    await seed(storage, 1)
    events = []
    original_indexes = migration._copy_indexes
    original_lock = migration.embedding_collection_lock

    async def indexes(*args, **kwargs):
        events.append("indexes")
        return await original_indexes(*args, **kwargs)

    @asynccontextmanager
    async def lock(*args, **kwargs):
        events.append("lock")
        async with original_lock(*args, **kwargs):
            yield

    monkeypatch.setattr(migration, "_copy_indexes", indexes)
    monkeypatch.setattr(migration, "embedding_collection_lock", lock)
    await migration.run_embedding_migration(storage, "corpus", embedder(), text)
    assert events.index("indexes") < events.index("lock")


async def test_planning_pages_source_by_64(storage: QdrantStorage, monkeypatch):
    await seed(storage, 65)
    raw = await storage.get_client()
    scroll = AsyncMock(wraps=raw.scroll)
    monkeypatch.setattr(raw, "scroll", scroll)
    await migration.plan_embedding_migration(storage, "corpus", embedder(), text)
    source_reads = [call for call in scroll.await_args_list if call.args[0] == "corpus"]
    assert len(source_reads) >= 2
    assert sum(call.kwargs["limit"] == 64 for call in source_reads) >= 2


async def test_copy_reads_only_sparse_vectors(storage: QdrantStorage, monkeypatch):
    await seed(storage, 2)
    raw = await storage.get_client()
    scroll = AsyncMock(wraps=raw.scroll)
    retrieve = AsyncMock(wraps=raw.retrieve)
    monkeypatch.setattr(raw, "scroll", scroll)
    monkeypatch.setattr(raw, "retrieve", retrieve)
    await migration.run_embedding_migration(storage, "corpus", embedder(), text)
    vector_reads = [
        call.kwargs["with_vectors"]
        for call in [*scroll.await_args_list, *retrieve.await_args_list]
        if call.kwargs.get("with_vectors")
    ]
    assert vector_reads and all(vectors == ["sparse"] for vectors in vector_reads)


def fragment(index: int, parent: int) -> PointStruct:
    item = point(index)
    item.payload = {
        "embedding_fragment": {
            "schema": 1,
            "parent_id": parent,
            "source_hash": "a" * 64,
            "start": 1,
            "end": 2,
            "index": 1,
            "count": 2,
        }
    }
    return item


async def seed_faults(storage: QdrantStorage) -> None:
    missing = point(2)
    missing.payload = {}
    invalid = point(3)
    invalid.payload = {"content": "invalid", "embedding_fragment": {"bad": True}}
    raw = await storage.get_client()
    await raw.upsert("corpus", [point(1), missing, invalid, fragment(4, 999)], wait=True)


@pytest.mark.parametrize("batch", [None, 7])
def test_cli_forwards_batch_points(batch: int | None, monkeypatch: pytest.MonkeyPatch):
    @asynccontextmanager
    async def resource(args):
        yield object()

    monkeypatch.setattr(cli_commands, "_open_storage", resource)
    monkeypatch.setattr(cli_commands, "_open_embedder", resource)
    monkeypatch.setattr(
        cli_commands,
        "_make_plan",
        AsyncMock(
            return_value=SimpleNamespace(source_collection="corpus", reverts_superseded=False)
        ),
    )
    run = AsyncMock(return_value=SimpleNamespace(state="built"))
    monkeypatch.setattr(cli_commands.backend, "run_embedding_migration", run)
    monkeypatch.setattr(cli_commands, "_emit_result", lambda *args: None)
    args = ["migrate", "corpus", "--quiet"]
    if batch is not None:
        args += ["--batch-points", str(batch)]
    assert cli.main(args) == 0
    assert run.await_args.kwargs["copy_batch_points"] == batch


async def test_plan_counts_and_blockers(storage: QdrantStorage):
    await seed_faults(storage)
    plan = await migration.plan_embedding_migration(
        storage, "corpus", embedder(), text, preflight_check=False
    )
    assert (plan.total_sources, plan.missing_sources) == (3, 1)
    assert (plan.invalid_lineage_sources, plan.orphaned_fragments) == (1, 1)
    assert len(plan.blockers) == 2
    assert "no recoverable text" in plan.blockers[0]
    assert "invalid lineage" in plan.blockers[1]


async def test_plan_reports_sources_without_a_sparse_vector(storage: QdrantStorage):
    """The build fails on them, however many sources it has embedded by then."""
    await seed(storage, 2)
    raw = await storage.get_client()
    await raw.delete_vectors("corpus", ["sparse"], points=[2])
    plan = await migration.plan_embedding_migration(
        storage, "corpus", embedder(), text, preflight_check=False
    )
    assert plan.missing_sparse_sources == 1
    assert ["no sparse vector" in blocker for blocker in plan.blockers] == [True]
    with pytest.raises(EmbeddingMigrationError, match="no retained sparse vector"):
        await migration.run_embedding_migration(storage, "corpus", embedder(), text)


async def test_resumed_build_completes_points_without_a_dense_vector(storage: QdrantStorage):
    await seed(storage, 2)
    built = await migration.run_embedding_migration(
        storage, "corpus", embedder(), text, build_only=True
    )
    raw = await storage.get_client()
    await raw.delete_vectors(built.target_collection, ["dense"], points=[2])
    result = await migration.run_embedding_migration(storage, "corpus", embedder(), text)
    assert result.target_collection == built.target_collection
    assert (result.reused_sources, result.embedded_sources) == (1, 1)
    points = await raw.retrieve(result.target_collection, [1, 2], with_vectors=True)
    assert [set(point.vector) for point in points] == [{"dense", "sparse"}] * 2


@pytest.mark.parametrize("faults", [False, True])
async def test_plan_warnings_identify_blockers(storage: QdrantStorage, caplog, faults: bool):
    if faults:
        await seed_faults(storage)
    else:
        await seed(storage, 1)
    with caplog.at_level(logging.WARNING, logger="vector_core.storage.embedding_migration.plan"):
        plan = await migration.plan_embedding_migration(
            storage, "corpus", embedder(), text, preflight_check=False
        )
    warnings = [r.message for r in caplog.records if r.name == migration._plan_logger.name]
    if faults:
        assert len(warnings) == 2
        assert "no recoverable text" in warnings[0]
        assert "invalid lineage" in warnings[1]
    else:
        assert plan.blockers == []
        assert warnings == []


async def test_build_warns_only_for_first_omitted_source(storage: QdrantStorage, caplog):
    items = [point(1), point(2)]
    for item in items:
        item.payload = {}
    raw = await storage.get_client()
    await raw.upsert("corpus", items, wait=True)
    with caplog.at_level(logging.WARNING, logger=migration.__name__):
        await migration.run_embedding_migration(
            storage, "corpus", embedder(), text, build_only=True
        )
    warnings = [r.message for r in caplog.records if r.name == migration.__name__]
    assert len(warnings) == 1
    assert "Source 1" in warnings[0] and "no recoverable text" in warnings[0]


async def test_build_warns_about_orphaned_fragments_first(storage: QdrantStorage, caplog):
    raw = await storage.get_client()
    await raw.upsert("corpus", [point(1), fragment(2, 999), fragment(3, 998)], wait=True)
    client = embedder()
    client.embed_all.side_effect = RuntimeError("stop at the first source")
    with (
        caplog.at_level(logging.WARNING, logger=migration.__name__),
        pytest.raises(migration.EmbeddingMigrationError),
    ):
        await migration.run_embedding_migration(storage, "corpus", client, text)
    [warning] = [r.message for r in caplog.records if r.name == migration.__name__]
    assert "Orphaned derived embedding fragment" in warning


async def test_orphan_parent_retrieval_is_batched(storage: QdrantStorage, monkeypatch):
    raw = await storage.get_client()
    await raw.upsert("corpus", [fragment(i, 1000 + i) for i in range(1, 201)], wait=True)
    retrieve = AsyncMock(wraps=raw.retrieve)
    monkeypatch.setattr(raw, "retrieve", retrieve)
    faults = [fault async for fault in migration._fragment_faults(raw, "corpus")]
    assert len(faults) == 200
    assert retrieve.await_count == 2
    assert [len(call.kwargs["ids"]) for call in retrieve.await_args_list] == [128, 72]


async def test_locked_scan_pages_by_64(storage: QdrantStorage, monkeypatch):
    await seed(storage, 65)
    raw = await storage.get_client()
    original_scroll = raw.scroll
    original_lock = migration.embedding_collection_lock
    locked = False
    limits = []

    @asynccontextmanager
    async def lock(*args, **kwargs):
        nonlocal locked
        async with original_lock(*args, **kwargs):
            locked = True
            try:
                yield
            finally:
                locked = False

    async def scroll(*args, **kwargs):
        if locked and kwargs.get("with_payload") is True:
            limits.append(kwargs["limit"])
        return await original_scroll(*args, **kwargs)

    monkeypatch.setattr(migration, "embedding_collection_lock", lock)
    monkeypatch.setattr(raw, "scroll", scroll)
    await migration.run_embedding_migration(storage, "corpus", embedder(), text)
    assert limits.count(64) >= 2
    assert all(limit == 64 for limit in limits)


async def test_configured_identity_plans_without_backend(storage: QdrantStorage, monkeypatch):
    await seed(storage, 1)
    client = embedder()
    await migration.run_embedding_migration(storage, "corpus", client, text)
    same = EmbeddingClient(model="new", dim=3, batch_size=2, concurrency=2)
    different = EmbeddingClient(model="other", dim=3)
    request = AsyncMock(side_effect=AssertionError("unexpected embedding request"))
    monkeypatch.setattr(EmbeddingClient, "_get_client", request)
    first = await migration.plan_embedding_migration(
        storage, "corpus", same, text, preflight_check=False
    )
    second = await migration.plan_embedding_migration(
        storage, "corpus", different, text, preflight_check=False
    )
    assert first.target_identity == same.configured_identity()
    assert first.needs_migration is False
    assert second.target_identity == different.configured_identity()
    assert second.needs_migration is True
    request.assert_not_called()
