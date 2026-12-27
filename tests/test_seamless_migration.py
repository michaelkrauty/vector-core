"""Staged migration, rollback and generation lifecycle against in-memory Qdrant."""

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock

import httpx
import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    PointStruct,
    SparseVector,
)

from vector_core.embeddings.client import EmbeddingClient, EmbeddingServiceError
from vector_core.settings import (
    VectorCoreSettings,
    VectorCoreSettingsMixin,
    _service_settings,
    settings,
)
from vector_core.storage import embedding_migration as migration
from vector_core.storage.embedding_fragments import FRAGMENT_KEY, is_derived_fragment, source_hash
from vector_core.storage.embedding_migration import (
    EmbeddingMigrationError,
    active_embedding_collection,
    embedding_collection_lock,
    ensure_embedding_collection,
    list_embedding_generations,
    plan_embedding_migration,
    prune_embedding_generations,
    rollback_embedding_migration,
    run_embedding_migration,
)
from vector_core.storage.qdrant import QdrantStorage


@pytest.fixture
async def storage(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "cache_dir", tmp_path)
    monkeypatch.setattr(settings, "embedding_auto_migrate", "always")
    result = QdrantStorage(url="http://isolated.invalid", embedding_dim=2)
    result._client = AsyncQdrantClient(location=":memory:")
    yield result
    await result.close()


def embedder(model="A", dim=3, **kwargs):
    client = EmbeddingClient(model=model, dim=dim, cache_namespace="test", **kwargs)
    client.embed_single = AsyncMock(return_value=[1.0] + [0.0] * (dim - 1))
    client.embed_all = AsyncMock(
        side_effect=lambda texts, **kwargs: [[1.0] + [0.0] * (dim - 1) for _ in texts]
    )
    client.discover_model_info = AsyncMock(return_value={"model": model})
    return client


def embedded_texts(client):
    return [text for call in client.embed_all.await_args_list for text in call.args[0]]


async def text(payload):
    return payload["content"]


def vectorize(_text):
    return SparseVector(indices=[1], values=[1.0])


def point(point_id, content, dim=2):
    return PointStruct(
        id=point_id,
        vector={
            "dense": [1.0] + [0.0] * (dim - 1),
            "sparse": SparseVector(indices=[2, 1], values=[0.1, 0.7]),
        },
        payload={"type": "document", "content": content},
    )


async def put(storage, collection, *points):
    await (await storage.get_client()).upsert(collection, list(points), wait=True)


async def remove(storage, collection, *ids):
    await (await storage.get_client()).delete(collection, points_selector=list(ids), wait=True)


async def seed(storage, count=3):
    await storage.create_collection("corpus", dense_dim=2)
    await put(storage, "corpus", *(point(i, f"source {i}") for i in range(1, count + 1)))


async def records(storage, collection):
    client = await storage.get_client()
    found, _ = await client.scroll(collection, with_payload=True, with_vectors=True, limit=1000)
    return {record.id: record for record in found}


async def contents(storage, collection):
    return {
        key: record.payload["content"]
        for key, record in (await records(storage, collection)).items()
        if key != 0 and not is_derived_fragment(record.payload)
    }


async def manifest(storage, collection):
    return (await storage.get_metadata(collection))["embedding_generation"]


async def set_manifest(storage, collection, value):
    client = await storage.get_client()
    await client.set_payload(collection, {"embedding_generation": value}, points=[0])


async def alias_target(storage):
    aliases = (await (await storage.get_client()).get_aliases()).aliases
    return next((a.collection_name for a in aliases if a.alias_name == "corpus__active"), None)


async def drop_alias(storage):
    client = await storage.get_client()
    await client.update_collection_aliases(
        change_aliases_operations=[
            DeleteAliasOperation(delete_alias=DeleteAlias(alias_name="corpus__active"))
        ]
    )


class hold_lock:
    """Hold the collection lock in another task."""

    def __init__(self, storage):
        self.storage, self.held, self.release = storage, asyncio.Event(), asyncio.Event()

    async def _run(self):
        async with embedding_collection_lock(self.storage, "corpus"):
            self.held.set()
            await self.release.wait()

    async def __aenter__(self):
        self.task = asyncio.create_task(self._run())
        await self.held.wait()

    async def __aexit__(self, *args):
        self.release.set()
        await self.task


# --- Settings ---


@pytest.fixture
def profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in list(os.environ):
        if name.startswith("VECTOR_"):
            monkeypatch.delenv(name)
    path = tmp_path / "embedding.toml"
    path.write_text(
        'active = "small"\n[servers]\ndocs = "large"\n'
        '[profiles.small]\nmodel = "small"\nquery_prefix = "q: "\n'
        '[profiles.large]\nmodel = "large"\ndim = 1024\nurl = "http://large.invalid"\n'
        'api_key = "k"\ncache_max_entries = 7\n'
    )
    monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", str(path))
    _service_settings.cache_clear()
    yield
    _service_settings.cache_clear()


def test_for_service_selects_profile(profiles):
    assert VectorCoreSettings.for_service().embedding_model == "small"
    docs = VectorCoreSettings.for_service("docs")
    assert isinstance(docs, VectorCoreSettings)
    assert (docs.embedding_model, docs.active_embedding_profile) == ("large", "large")
    assert VectorCoreSettings.for_service("other").embedding_model == "small"
    assert VectorCoreSettings.for_service("docs", profile_name="small").embedding_model == "small"
    assert VectorCoreSettings.embedding_service_name is None


def test_mixin_scopes_to_its_service(profiles, monkeypatch):
    class Docs(VectorCoreSettingsMixin):
        embedding_service_name: ClassVar[str | None] = "docs"

    class Plain(VectorCoreSettingsMixin):
        pass

    monkeypatch.setattr(settings, "embedding_model", "global")
    assert Docs().embedding_model == "large"
    assert Plain().embedding_model == "global"


@pytest.mark.parametrize("mixin", [False, True])
def test_client_from_settings_ignores_global_settings(profiles, monkeypatch, tmp_path, mixin):
    class Docs(VectorCoreSettingsMixin):
        embedding_service_name: ClassVar[str | None] = "docs"

    monkeypatch.setattr(settings, "embedding_query_prefix", "leak: ")
    monkeypatch.setenv("VECTOR_CACHE_DIR", str(tmp_path))
    client = EmbeddingClient.from_settings(
        Docs() if mixin else VectorCoreSettings.for_service("docs"), batch_size=3
    )
    assert (client.model, client.dim, client.base_url) == ("large", 1024, "http://large.invalid")
    assert (client.query_prefix, client._api_key, client.batch_size) == ("", "k", 3)
    assert client._cache_path == tmp_path / "embeddings.db"
    assert client._cache_max_entries == 7
    assert EmbeddingClient.from_settings(Docs(), model="override").model == "override"


# --- Binding ---


def test_api_key_rotation_keeps_identity():
    before, after = (embedder(api_key=key).configured_identity() for key in ("one", "two"))
    assert before == after


@pytest.mark.parametrize(
    "damage", [{"schema": 3}, {"schema": "2"}, {"identity": {"from_the_future": 1}}]
)
async def test_unknown_manifest_fails_closed(storage, damage):
    generation = await ensure_embedding_collection(storage, "corpus", embedder(), text)
    value = await manifest(storage, generation.physical_name)
    await set_manifest(storage, generation.physical_name, {**value, **damage})
    before = await storage.list_collections()
    for model in ("A", "B"):
        with pytest.raises(EmbeddingMigrationError, match="manifest"):
            await ensure_embedding_collection(storage, "corpus", embedder(model), text)
    assert await storage.list_collections() == before
    assert [info.state for info in await list_embedding_generations(storage)] == ["unknown"]


async def test_schema_1_manifest_is_read_and_migrated(storage):
    first = await ensure_embedding_collection(storage, "corpus", embedder(), text)
    value = await manifest(storage, first.physical_name)
    legacy = {key: value[key] for key in ("logical_name", "identity", "source", "state")}
    await set_manifest(storage, first.physical_name, {"schema": 1, **legacy})
    same = await ensure_embedding_collection(storage, "corpus", embedder(), text)
    assert same.physical_name == first.physical_name
    second = await ensure_embedding_collection(storage, "corpus", embedder("B"), text)
    value = await manifest(storage, second.physical_name)
    assert (value["schema"], value["epoch"]) == (2, 2)
    assert value["previous_collection"] == first.physical_name
    assert value["superseded_fingerprints"] == [first.identity.document_fingerprint]


@pytest.mark.parametrize(
    "change",
    [
        {"query_prefix": "q: "},
        {"query_suffix": "?"},
        {"base_url": "http://elsewhere.invalid"},
        {"api_key": "rotated"},
    ],
)
async def test_query_and_endpoint_changes_never_reembed(storage, change):
    await seed(storage)
    first = await ensure_embedding_collection(storage, "corpus", embedder(), text)
    client = embedder(**change)
    for _ in range(2):
        bound = await ensure_embedding_collection(storage, "corpus", client, text, lock_held=True)
        assert bound.physical_name == first.physical_name
    client.embed_all.assert_not_awaited()


async def test_stale_client_cannot_migrate_backward(storage):
    await seed(storage)
    await ensure_embedding_collection(storage, "corpus", embedder("A"), text)
    second = await ensure_embedding_collection(storage, "corpus", embedder("B"), text)
    with pytest.raises(EmbeddingMigrationError, match="superseded embedding model"):
        await ensure_embedding_collection(storage, "corpus", embedder("A"), text)
    assert await active_embedding_collection(storage, "corpus") == second.physical_name
    plan = await plan_embedding_migration(storage, "corpus", embedder("A"), text)
    assert plan.reverts_superseded
    third = await ensure_embedding_collection(
        storage, "corpus", embedder("A"), text, allow_rollback=True
    )
    value = await manifest(storage, third.physical_name)
    assert value["epoch"] == 3
    assert value["superseded_fingerprints"] == [second.identity.document_fingerprint]


def test_superseded_fingerprints_are_unique_and_capped():
    identity = embedder().configured_identity()
    active = migration._Manifest(
        "corpus", identity, "ready", None, 4, None, tuple(map(str, range(40))), 0, 0
    )
    target = embedder("B").configured_identity()
    fields = migration._cutover_fields("source", active, target)
    assert len(fields["superseded_fingerprints"]) == 32
    assert fields["superseded_fingerprints"][-2:] == ["39", identity.document_fingerprint]
    assert fields["epoch"] == 5


async def test_auto_migrate_policy(storage, monkeypatch):
    await seed(storage)
    with pytest.raises(EmbeddingMigrationError, match="vector-core-embed migrate"):
        await ensure_embedding_collection(storage, "corpus", embedder(), text, auto_migrate="never")
    monkeypatch.setattr(settings, "embedding_auto_migrate", "auto")
    monkeypatch.setattr(settings, "embedding_inline_migration_max_points", 2)
    with pytest.raises(EmbeddingMigrationError, match="vector-core-embed migrate"):
        await ensure_embedding_collection(storage, "corpus", embedder(), text)
    assert await storage.list_collections() == ["corpus"]
    await ensure_embedding_collection(
        storage, "corpus", embedder(), text, inline_migration_max_points=3
    )
    # A new index and an existing compatible one never need a migration.
    for name in ("corpus", "new"):
        await ensure_embedding_collection(storage, name, embedder(), text, auto_migrate="never")


async def test_cold_read_binds_while_the_lock_is_held(storage):
    generation = await ensure_embedding_collection(storage, "corpus", embedder(), text)
    async with hold_lock(storage):
        bound = await asyncio.wait_for(
            ensure_embedding_collection(storage, "corpus", embedder(), text), timeout=10
        )
    assert bound.physical_name == generation.physical_name


async def test_dangling_alias_does_not_revive_legacy_collection(storage):
    await seed(storage)
    generation = await ensure_embedding_collection(storage, "corpus", embedder(), text)
    await drop_alias(storage)
    with pytest.raises(EmbeddingMigrationError, match="corpus__active"):
        await active_embedding_collection(storage, "corpus")
    assert await prune_embedding_generations(storage, keep_retained=0, dry_run=False) == []
    client = await storage.get_client()
    await client.update_collection_aliases(
        change_aliases_operations=[
            CreateAliasOperation(
                create_alias=CreateAlias(
                    collection_name=generation.physical_name, alias_name="corpus__active"
                )
            )
        ]
    )
    assert await active_embedding_collection(storage, "corpus") == generation.physical_name


@pytest.mark.parametrize("schema", [1, 2])
async def test_lost_alias_never_creates_an_empty_index(storage, schema):
    generation = await ensure_embedding_collection(storage, "corpus", embedder(), text)
    if schema == 1:
        value = await manifest(storage, generation.physical_name)
        legacy = {key: value[key] for key in ("logical_name", "identity", "source", "state")}
        await set_manifest(storage, generation.physical_name, {"schema": 1, **legacy})
    await drop_alias(storage)
    for operation in (ensure_embedding_collection, run_embedding_migration):
        with pytest.raises(EmbeddingMigrationError, match="corpus__active"):
            await operation(storage, "corpus", embedder(), text)
    assert await storage.list_collections() == [generation.physical_name]
    assert await active_embedding_collection(storage, "unrelated") is None


@pytest.mark.parametrize("remote", [True, False])
async def test_scans_tolerate_a_collection_deleted_meanwhile(storage, monkeypatch, remote):
    await seed(storage)
    monkeypatch.setattr(storage, "list_collections", AsyncMock(return_value=["vcgen_gone"]))
    if remote:
        error = UnexpectedResponse(404, "Not Found", b"", httpx.Headers())
        monkeypatch.setattr(storage, "get_metadata", AsyncMock(side_effect=error))
    assert await active_embedding_collection(storage, "corpus") == "corpus"
    assert await list_embedding_generations(storage) == []
    error = UnexpectedResponse(500, "Broken", b"", httpx.Headers())
    monkeypatch.setattr(storage, "get_metadata", AsyncMock(side_effect=error))
    with pytest.raises(UnexpectedResponse):
        await active_embedding_collection(storage, "corpus")
    with pytest.raises(UnexpectedResponse):
        await list_embedding_generations(storage)


async def test_client_settings_decide_the_migration_policy(storage):
    await seed(storage)

    def client(policy, limit, **overrides):
        config = VectorCoreSettings(
            embedding_model="A",
            embedding_dim=3,
            embedding_auto_migrate=policy,
            embedding_inline_migration_max_points=limit,
        )
        made = EmbeddingClient.from_settings(config, **overrides)
        stub = embedder()
        made.embed_single, made.embed_all = stub.embed_single, stub.embed_all
        return made

    for refused in (
        client("never", 9),
        client("auto", 0),
        client("always", 9, auto_migrate="never"),
    ):
        with pytest.raises(EmbeddingMigrationError, match="vector-core-embed migrate"):
            await ensure_embedding_collection(storage, "corpus", refused, text)
    assert EmbeddingClient(dim=3).auto_migrate is None
    # Explicit arguments outrank the client.
    await ensure_embedding_collection(
        storage,
        "corpus",
        client("never", 0),
        text,
        auto_migrate="auto",
        inline_migration_max_points=3,
    )


async def test_failed_first_publication_keeps_legacy_collection_usable(storage, monkeypatch):
    await seed(storage)
    with monkeypatch.context() as patch:
        patch.setattr(migration, "_publish", AsyncMock(side_effect=RuntimeError("offline")))
        with pytest.raises(EmbeddingMigrationError, match="offline"):
            await ensure_embedding_collection(storage, "corpus", embedder(), text)
    assert await active_embedding_collection(storage, "corpus") == "corpus"


@pytest.mark.parametrize("timeout", [False, True])
async def test_lost_alias_after_an_unconfirmed_cutover_never_revives_legacy(
    storage, monkeypatch, timeout
):
    await seed(storage)
    client = await storage.get_client()
    update = client.update_collection_aliases

    async def commit(**kwargs):
        result = await update(**kwargs)
        if timeout:
            raise TimeoutError("alias response lost")
        # After the alias moves, even a persistent metadata outage must be safe.
        patch.setattr(client, "set_payload", AsyncMock(side_effect=OSError("offline")))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(client, "update_collection_aliases", commit)
        if timeout:
            with pytest.raises(EmbeddingMigrationError, match="alias response lost"):
                await ensure_embedding_collection(storage, "corpus", embedder(), text)
        else:
            await ensure_embedding_collection(storage, "corpus", embedder(), text)
    target = await active_embedding_collection(storage, "corpus")
    assert target and target != "corpus"
    await put(storage, target, point(4, "new after cutover", 3))
    await drop_alias(storage)
    assert await active_embedding_collection(storage, "corpus") == target
    # The next operation under the lock restores and confirms the alias.
    async with embedding_collection_lock(storage, "corpus"):
        await ensure_embedding_collection(storage, "corpus", embedder(), text, lock_held=True)
    assert await alias_target(storage) == target
    await drop_alias(storage)
    with pytest.raises(EmbeddingMigrationError, match="corpus__active"):
        await active_embedding_collection(storage, "corpus")


@pytest.mark.parametrize("operation", ["ensure", "migrate", "rollback"])
@pytest.mark.parametrize("legacy", [True, False])
async def test_first_publication_interrupted_before_its_alias_stays_usable(
    storage, monkeypatch, legacy, operation
):
    if legacy:
        await seed(storage)
    client = await storage.get_client()
    with monkeypatch.context() as patch:
        patch.setattr(
            client, "update_collection_aliases", AsyncMock(side_effect=TimeoutError("killed"))
        )
        with pytest.raises(EmbeddingMigrationError, match="killed"):
            await ensure_embedding_collection(storage, "corpus", embedder(), text)
    assert await alias_target(storage) is None
    target = await active_embedding_collection(storage, "corpus")
    assert target.startswith("vcgen_")
    assert len(await contents(storage, target)) == (3 if legacy else 0)
    # A lock-free reader binds, and what a writer adds is kept.
    bound = await ensure_embedding_collection(storage, "corpus", embedder(), text)
    assert bound.physical_name == target
    await put(storage, target, point(7, "added", 3))
    if operation == "ensure":
        async with embedding_collection_lock(storage, "corpus"):
            await ensure_embedding_collection(storage, "corpus", embedder(), text, lock_held=True)
    elif operation == "migrate":
        result = await run_embedding_migration(storage, "corpus", embedder(), text)
        assert (result.state, result.target_collection) == ("unchanged", target)
    else:
        with pytest.raises(EmbeddingMigrationError):
            await rollback_embedding_migration(storage, "corpus")
    assert await alias_target(storage) == target
    assert (await contents(storage, target))[7] == "added"
    await drop_alias(storage)
    with pytest.raises(EmbeddingMigrationError, match="corpus__active"):
        await active_embedding_collection(storage, "corpus")


@pytest.mark.parametrize("change", [None, "added", "changed", "removed"])
async def test_migrate_restores_a_missing_alias_only_of_an_unchanged_copy(storage, change):
    """v2.0.1 left a ready, published generation without an alias when it was killed."""
    await seed(storage)
    target = (await run_embedding_migration(storage, "corpus", embedder(), text)).target_collection
    value = await manifest(storage, target)
    del value["alias_pending"]
    await set_manifest(storage, target, value)
    await drop_alias(storage)
    if change == "removed":
        await remove(storage, target, 2)
    elif change:
        await put(storage, target, point(9 if change == "added" else 2, "newer", 3))
    client = embedder()
    if change:
        with pytest.raises(EmbeddingMigrationError, match="corpus__active"):
            await run_embedding_migration(storage, "corpus", client, text)
        assert await alias_target(storage) is None
    else:
        result = await run_embedding_migration(storage, "corpus", client, text)
        assert (result.state, result.target_collection) == ("unchanged", target)
        assert await alias_target(storage) == target
    client.embed_all.assert_not_awaited()


@pytest.mark.parametrize("http_error", [False, True])
async def test_rejected_alias_change_keeps_legacy_usable_and_allows_retry(
    storage, monkeypatch, http_error
):
    await seed(storage)
    client = await storage.get_client()
    with monkeypatch.context() as patch:
        rejected = UnexpectedResponse(400, "Rejected", b"", httpx.Headers()) if http_error else None
        patch.setattr(
            client, "update_collection_aliases", AsyncMock(side_effect=rejected, return_value=False)
        )
        with pytest.raises(EmbeddingMigrationError, match="[Rr]ejected"):
            await run_embedding_migration(storage, "corpus", embedder(), text)
    assert await active_embedding_collection(storage, "corpus") == "corpus"
    assert (await run_embedding_migration(storage, "corpus", embedder(), text)).state == "published"


@pytest.mark.parametrize("applied", [False, True])
async def test_failed_marker_write_does_not_attempt_the_alias_swap(storage, monkeypatch, applied):
    await seed(storage)
    client = await storage.get_client()
    update = AsyncMock(wraps=client.update_collection_aliases)
    set_payload = client.set_payload

    async def lose_response(collection, payload, **kwargs):
        if payload["embedding_generation"].get("published"):
            if applied:
                await set_payload(collection, payload, **kwargs)
            raise TimeoutError("marker response lost")
        return await set_payload(collection, payload, **kwargs)

    monkeypatch.setattr(client, "update_collection_aliases", update)
    monkeypatch.setattr(client, "set_payload", lose_response)
    with pytest.raises(EmbeddingMigrationError, match="marker response lost"):
        await ensure_embedding_collection(storage, "corpus", embedder(), text)
    update.assert_not_awaited()
    assert await active_embedding_collection(storage, "corpus") == "corpus"


# --- Copy ---


async def test_copy_embeds_in_windows(storage):
    await seed(storage, 20)
    client = embedder(batch_size=4, concurrency=2)
    generation = await ensure_embedding_collection(storage, "corpus", client, text)
    assert [len(call.args[0]) for call in client.embed_all.await_args_list] == [8, 8, 4]
    assert await contents(storage, generation.physical_name) == await contents(storage, "corpus")


async def test_window_assigns_each_vector_to_its_own_span(storage):
    await storage.create_collection("corpus", dense_dim=2)
    await put(
        storage, "corpus", point(1, "alpha beta gamma " * 4), point(2, "x"), point(3, "delta " * 9)
    )
    client = embedder(max_input_bytes=30)
    client.embed_all.side_effect = lambda texts, **kwargs: [
        [float(len(value)), float(ord(value[0])), 1.0] for value in texts
    ]
    generation = await ensure_embedding_collection(
        storage, "corpus", client, text, vectorize=vectorize
    )
    copied = await records(storage, generation.physical_name)
    assert len(copied) > 4
    for record in copied.values():
        if record.payload["type"] == "__metadata__":
            continue
        marker = record.payload[FRAGMENT_KEY]
        value = record.payload["content"]
        if marker["index"] == 0:
            value = value[: marker["end"]]
        dense = record.vector["dense"]
        assert dense[0] / dense[2] == pytest.approx(len(value))
        assert dense[1] / dense[2] == pytest.approx(ord(value[0]))


async def test_single_span_group_is_verified_without_a_scroll():
    client = AsyncMock()
    payload = {"content": "abc", "embedding_text_field": "content"}
    marker = {
        "schema": 1,
        "parent_id": 1,
        "source_hash": source_hash("abc"),
        "start": 0,
        "end": 3,
        "index": 0,
        "count": 1,
    }
    await migration._verify_fragment_group(client, "corpus", 1, payload, marker)
    with pytest.raises(EmbeddingMigrationError, match="uncovered"):
        await migration._verify_fragment_group(client, "corpus", 1, payload, {**marker, "end": 2})
    client.scroll.assert_not_awaited()


# --- Staged migration ---


async def test_plan_is_read_only(storage):
    await seed(storage)
    await put(
        storage,
        "corpus",
        PointStruct(id=9, vector=point(9, "x").vector, payload={"type": "document"}),
    )
    before = await records(storage, "corpus")
    client = embedder()
    client.discover_model_info.side_effect = EmbeddingServiceError("not supported")
    plan = await plan_embedding_migration(storage, "corpus", client)
    assert plan.needs_migration and plan.source_collection == "corpus"
    assert (plan.total_sources, plan.missing_sources, plan.total_chars) == (4, 1, 24)
    assert plan.model_info is None and plan.resumable_collection is None
    client.embed_all.assert_not_awaited()
    offline = embedder()
    await plan_embedding_migration(storage, "corpus", offline, preflight_check=False)
    offline.embed_single.assert_not_awaited()
    assert await storage.list_collections() == ["corpus"]
    assert await records(storage, "corpus") == before


async def test_interrupted_build_resumes_and_reconciles_live_writes(storage):
    await seed(storage, 6)
    client = embedder()
    started = asyncio.Event()

    async def stall(texts, **kwargs):
        if started.is_set() or client.embed_all.await_count < 2:
            return [[1.0, 0.0, 0.0] for _ in texts]
        started.set()
        await asyncio.Event().wait()

    client.embed_all.side_effect = stall
    task = asyncio.create_task(
        run_embedding_migration(storage, "corpus", client, text, copy_batch_points=2)
    )
    await started.wait()
    # The build does not hold the lock, so writers proceed.
    async with asyncio.timeout(10), embedding_collection_lock(storage, "corpus"):
        await put(storage, "corpus", point(1, "changed 1"), point(7, "added 7"))
        await remove(storage, "corpus", 2)
    with pytest.raises(EmbeddingMigrationError, match="is running"):
        await run_embedding_migration(storage, "corpus", embedder(), text)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    plan = await plan_embedding_migration(storage, "corpus", embedder(), text)
    assert plan.resumable_sources == 2
    value = await manifest(storage, plan.resumable_collection)
    assert (value["state"], value["copied_sources"], value["total_sources"]) == ("building", 2, 6)
    assert await active_embedding_collection(storage, "corpus") == "corpus"

    await storage.store_metadata("corpus", {"revision": "latest"})
    client = embedder()
    progress = []
    live = [point(8, "added 8"), point(4, "changed 4")]

    def write_during_build(event):
        progress.append(event)

    async def embed(texts, **kwargs):
        if live:
            await put(storage, "corpus", live.pop())
            await remove(storage, "corpus", 3) if not live else None
        return [[1.0, 0.0, 0.0] for _ in texts]

    client.embed_all.side_effect = embed
    result = await run_embedding_migration(
        storage,
        "corpus",
        client,
        text,
        copy_batch_points=2,
        progress_callback=write_during_build,
    )
    assert (result.state, result.target_collection) == ("published", plan.resumable_collection)
    assert await active_embedding_collection(storage, "corpus") == result.target_collection
    expected = await contents(storage, "corpus")
    assert await contents(storage, result.target_collection) == expected
    assert (expected[1], expected[4], expected[8]) == ("changed 1", "changed 4", "added 8")
    assert not {2, 3} & expected.keys()
    metadata = await storage.get_metadata(result.target_collection)
    assert metadata["revision"] == "latest"
    assert metadata["embedding_generation"]["published"] is True
    assert {event.stage for event in progress} == {"build", "catch_up"}


async def test_build_only_then_publish_embeds_once(storage):
    await seed(storage, 4)
    built = await run_embedding_migration(storage, "corpus", embedder(), text, build_only=True)
    assert built.state == "built" and built.embedded_sources == 4
    assert await active_embedding_collection(storage, "corpus") == "corpus"
    client = embedder()
    # A finalizer's own points must survive catch-up.
    published = await run_embedding_migration(
        storage,
        "corpus",
        client,
        text,
        finalize_candidate=lambda target: put(storage, target, point(50, "final", 3)),
    )
    assert published.state == "published"
    assert published.target_collection == built.target_collection
    assert 50 in await contents(storage, published.target_collection)
    client.embed_all.assert_not_awaited()
    assert (await run_embedding_migration(storage, "corpus", client, text)).state == "unchanged"


async def unpublished_build(storage, monkeypatch, model, *, published):
    """Leave a finished build as a process killed just before the alias change does."""
    with monkeypatch.context() as patch:
        patch.setattr(migration, "_publish", AsyncMock(side_effect=RuntimeError("killed")))
        with pytest.raises(EmbeddingMigrationError, match="killed"):
            await run_embedding_migration(storage, "corpus", embedder(model), text)
    names = [info.collection for info in await list_embedding_generations(storage, "corpus")]
    for name in names:
        value = await manifest(storage, name)
        if value["identity"]["model"] == model:
            assert value["state"] == "ready" and "resumable" not in value
            if published:
                await set_manifest(storage, name, {**value, "published": True})
            return name
    raise AssertionError("no candidate")


@pytest.mark.parametrize(
    ("aliased", "published"), [(False, False), (True, False), (True, True)]
)
async def test_finished_build_resumes_after_its_publication_was_interrupted(
    storage, monkeypatch, aliased, published
):
    await seed(storage, 4)
    source = "corpus"
    if aliased:
        first = await run_embedding_migration(storage, "corpus", embedder("A"), text)
        source = first.target_collection
    target = await unpublished_build(storage, monkeypatch, "B", published=published)
    # Writers went on with the old generation.
    assert await active_embedding_collection(storage, "corpus") == source
    await put(storage, source, point(2, "changed", 3 if aliased else 2))
    await remove(storage, source, 3)
    plan = await plan_embedding_migration(storage, "corpus", embedder("B"), text)
    assert (plan.resumable_collection, plan.resumable_sources) == (target, 4)

    client = embedder("B")
    result = await run_embedding_migration(storage, "corpus", client, text)
    assert (result.state, result.target_collection) == ("published", target)
    assert embedded_texts(client) == ["changed"]
    assert (result.reused_sources, result.deleted_sources) == (2, 1)
    expected = {1: "source 1", 2: "changed", 4: "source 4"}
    assert await contents(storage, target) == expected
    assert await alias_target(storage) == target
    # What was active before is no candidate.
    fresh = await run_embedding_migration(storage, "corpus", embedder("A"), text)
    assert fresh.target_collection != source and fresh.reused_sources == 0


async def test_migration_never_takes_a_build_that_is_being_published(storage, monkeypatch):
    await seed(storage)
    await run_embedding_migration(storage, "corpus", embedder("A"), text)
    client = await storage.get_client()
    update = client.update_collection_aliases
    started, finish = asyncio.Event(), asyncio.Event()

    async def delayed(**kwargs):
        started.set()
        await finish.wait()
        return await update(**kwargs)

    monkeypatch.setattr(client, "update_collection_aliases", delayed)
    inline = asyncio.create_task(
        ensure_embedding_collection(storage, "corpus", embedder("B"), text)
    )
    await asyncio.wait_for(started.wait(), 30)
    staged = asyncio.create_task(run_embedding_migration(storage, "corpus", embedder("B"), text))
    await asyncio.sleep(0.3)
    assert not staged.done()
    finish.set()
    target = (await inline).physical_name
    with pytest.raises(EmbeddingMigrationError, match="superseded"):
        await staged
    assert await active_embedding_collection(storage, "corpus") == target
    assert (await manifest(storage, target))["state"] == "ready"


async def test_prune_keeps_a_finished_unpublished_build(storage, monkeypatch):
    await seed(storage)
    old = (await run_embedding_migration(storage, "corpus", embedder("A"), text)).target_collection
    active = await run_embedding_migration(storage, "corpus", embedder("B"), text)
    target = await unpublished_build(storage, monkeypatch, "C", published=True)
    removed = await prune_embedding_generations(storage, keep_retained=0, dry_run=False)
    assert [info.collection for info in removed] == [old]
    removed = await prune_embedding_generations(storage, include_building=True, dry_run=False)
    assert [info.collection for info in removed] == [target]
    assert await active_embedding_collection(storage, "corpus") == active.target_collection


async def test_fresh_build_ignores_candidate(storage):
    await seed(storage)
    built = await run_embedding_migration(storage, "corpus", embedder(), text, build_only=True)
    fresh = await run_embedding_migration(storage, "corpus", embedder(), text, resume=False)
    assert fresh.target_collection != built.target_collection


async def test_incomplete_fragment_group_is_rebuilt_on_resume(storage):
    await storage.create_collection("corpus", dense_dim=2)
    await put(storage, "corpus", point(1, "alpha beta gamma " * 4), point(2, "short"))

    async def run(client, **kwargs):
        return await run_embedding_migration(
            storage, "corpus", client, text, vectorize=vectorize, **kwargs
        )

    built = await run(embedder(max_input_bytes=30), build_only=True)
    candidate = await records(storage, built.target_collection)
    child = next(key for key, r in candidate.items() if is_derived_fragment(r.payload))
    await remove(storage, built.target_collection, child)
    # The other source shrinks from several fragments to one.
    await put(storage, "corpus", point(2, "now this is several fragments long, not just one"))
    await run(embedder(max_input_bytes=30), build_only=True)
    await put(storage, "corpus", point(2, "short"))
    client = embedder(max_input_bytes=30)
    result = await run(client)
    copied = await records(storage, result.target_collection)
    assert copied.keys() == candidate.keys()
    assert embedded_texts(client) == ["short"]


@pytest.mark.parametrize("missing_parent", [False, True])
async def test_resume_reconciles_fragments_of_changed_and_deleted_sources(storage, missing_parent):
    await seed(storage, 1)
    removed = "00000000-0000-0000-0000-000000000003"
    await put(storage, "corpus", point(2, "old text " * 12), point(removed, "obsolete " * 12))
    built = await run_embedding_migration(
        storage, "corpus", embedder(max_input_bytes=30), text, vectorize=vectorize, build_only=True
    )
    target = built.target_collection
    if missing_parent:
        # A previous repair may already have deleted the incomplete canonical points.
        await remove(storage, target, 2, removed)
    else:
        raw = await storage.get_client()
        await raw.delete_vectors(target, ["dense"], points=[2, removed])
    await put(storage, "corpus", point(2, "short"))
    await remove(storage, "corpus", removed)

    client = embedder(max_input_bytes=30)
    result = await run_embedding_migration(storage, "corpus", client, text, vectorize=vectorize)
    assert result.target_collection == target
    assert embedded_texts(client) == ["short"]
    assert (result.embedded_sources, result.reused_sources, result.deleted_sources) == (1, 1, 1)
    assert set(await records(storage, target)) == {0, 1, 2}
    assert await contents(storage, target) == await contents(storage, "corpus")


async def test_resume_drops_a_damaged_child_after_its_source_shrinks(storage):
    await seed(storage, 1)
    await put(storage, "corpus", point(2, "old text " * 12))
    client = embedder(max_input_bytes=30)
    built = await run_embedding_migration(
        storage, "corpus", client, text, vectorize=vectorize, build_only=True
    )
    target = built.target_collection
    candidate = await records(storage, target)
    child = next(r for r in candidate.values() if is_derived_fragment(r.payload))
    marker = dict(child.payload[FRAGMENT_KEY])
    del marker["index"]
    raw = await storage.get_client()
    await raw.set_payload(target, {FRAGMENT_KEY: marker}, points=[child.id])
    await put(storage, "corpus", point(2, "short"))

    result = await run_embedding_migration(storage, "corpus", client, text, vectorize=vectorize)
    assert result.target_collection == target
    assert (result.embedded_sources, result.reused_sources) == (1, 1)
    assert set(await records(storage, target)) == {0, 1, 2}
    assert await contents(storage, target) == await contents(storage, "corpus")


@pytest.mark.parametrize("rollback", [False, True])
@pytest.mark.parametrize(
    ("missing", "dormant"), [("dense", False), ("sparse", False), ("dense", True)]
)
async def test_reuse_repairs_only_the_group_with_an_incomplete_child(
    storage, rollback, missing, dormant
):
    await seed(storage, 1)
    raw_text = "long text " * 12
    await put(storage, "corpus", point(2, raw_text))
    first = await run_embedding_migration(
        storage,
        "corpus",
        embedder(max_input_bytes=30),
        text,
        vectorize=vectorize,
        build_only=not rollback,
    )
    target = first.target_collection
    if rollback:
        active = await run_embedding_migration(storage, "corpus", embedder("B"), text)
    before = await records(storage, target)
    child = next(key for key, record in before.items() if is_derived_fragment(record.payload))
    raw = await storage.get_client()
    await raw.delete_vectors(target, [missing], points=[child])
    if dormant:
        await raw.set_payload(target, {"embedding_dormant": True}, points=[child])
    client = embedder(max_input_bytes=30)
    if rollback:
        damaged = await records(storage, target)
        with pytest.raises(EmbeddingMigrationError, match="embedder"):
            await rollback_embedding_migration(storage, "corpus")
        assert await active_embedding_collection(storage, "corpus") == active.target_collection
        assert await records(storage, target) == damaged
        result = await rollback_embedding_migration(
            storage, "corpus", embedder=client, vectorize=vectorize
        )
    else:
        result = await run_embedding_migration(storage, "corpus", client, text, vectorize=vectorize)
    assert result.target_collection == target
    assert (result.embedded_sources, result.reused_sources) == (1, 1)
    assert "".join(embedded_texts(client)) == raw_text
    assert (await records(storage, target))[child] == before[child]


async def test_build_fails_if_source_is_superseded(storage):
    await seed(storage)
    client = embedder("A")

    async def supersede(texts, **kwargs):
        await ensure_embedding_collection(storage, "corpus", embedder("B"), text)
        return [[1.0, 0.0, 0.0] for _ in texts]

    client.embed_all.side_effect = supersede
    with pytest.raises(EmbeddingMigrationError, match="superseded during the build"):
        await run_embedding_migration(storage, "corpus", client, text)


async def test_migrating_a_missing_collection_fails(storage):
    with pytest.raises(EmbeddingMigrationError, match="No active collection found for 'corpus'"):
        await run_embedding_migration(storage, "corpus", embedder(), text)
    assert await storage.list_collections() == []


async def test_interrupted_shrink_is_completed_on_resume(storage):
    await storage.create_collection("corpus", dense_dim=2)
    for key in (1, "00000000-0000-0000-0000-000000000001"):
        await put(storage, "corpus", point(key, "alpha beta gamma " * 4))

    async def run(**kwargs):
        client = embedder(max_input_bytes=30)
        return await run_embedding_migration(
            storage, "corpus", client, text, vectorize=vectorize, **kwargs
        )

    await run(build_only=True)
    for key in (1, "00000000-0000-0000-0000-000000000001"):
        await put(storage, "corpus", point(key, "short"))
    client = await storage.get_client()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(client, "delete", AsyncMock(side_effect=RuntimeError("interrupted")))
        with pytest.raises(EmbeddingMigrationError, match="interrupted"):
            await run(build_only=True)
    result = await run()
    assert result.state == "published"
    assert (result.embedded_sources, result.reused_sources) == (0, 2)
    assert len(await records(storage, result.target_collection)) == 3


async def test_build_leaves_unreadable_sources_for_catch_up(storage):
    await seed(storage)
    failures = []

    async def flaky(payload):
        if payload["content"] == "source 2" and not failures:
            failures.append(payload)
            raise OSError("transient")
        return payload["content"]

    result = await run_embedding_migration(storage, "corpus", embedder(), flaky)
    assert failures
    assert await contents(storage, result.target_collection) == await contents(storage, "corpus")

    async def broken(payload):
        raise OSError("permanent")

    await seed_again(storage)
    with pytest.raises(EmbeddingMigrationError, match="permanent"):
        await run_embedding_migration(storage, "again", embedder(), broken)
    assert await active_embedding_collection(storage, "again") == "again"


async def seed_again(storage):
    await storage.create_collection("again", dense_dim=2)
    await put(storage, "again", point(1, "source"))


# --- Rollback ---


async def migrate_twice(storage):
    await seed(storage)
    first = await run_embedding_migration(storage, "corpus", embedder("A"), text)
    second = await run_embedding_migration(storage, "corpus", embedder("B"), text)
    return first.target_collection, second.target_collection


async def test_rollback_without_new_points_needs_no_embedder(storage):
    first, second = await migrate_twice(storage)
    await remove(storage, second, 1)
    result = await rollback_embedding_migration(storage, "corpus")
    assert (result.target_collection, result.epoch) == (first, 3)
    assert (result.embedded_sources, result.deleted_sources) == (0, 1)
    assert await active_embedding_collection(storage, "corpus") == first
    assert await contents(storage, first) == {2: "source 2", 3: "source 3"}
    assert (await manifest(storage, first))["previous_collection"] == second
    # Clients still configured for the abandoned model cannot undo the rollback.
    with pytest.raises(EmbeddingMigrationError, match="superseded embedding model"):
        await ensure_embedding_collection(storage, "corpus", embedder("B"), text)
    bound = await ensure_embedding_collection(storage, "corpus", embedder("A"), text)
    assert bound.physical_name == first


async def test_rollback_embeds_only_the_delta(storage):
    first, second = await migrate_twice(storage)
    await put(storage, second, point(1, "changed", 3), point(9, "added", 3))
    await remove(storage, second, 2)
    before = await records(storage, first)
    with pytest.raises(EmbeddingMigrationError, match="embedder"):
        await rollback_embedding_migration(storage, "corpus", text_resolver=text)
    with pytest.raises(EmbeddingMigrationError, match="does not match"):
        await rollback_embedding_migration(storage, "corpus", embedder=embedder("B"))
    assert await records(storage, first) == before
    assert await active_embedding_collection(storage, "corpus") == second
    client = embedder("A")
    result = await rollback_embedding_migration(storage, "corpus", embedder=client)
    assert sorted(embedded_texts(client)) == ["added", "changed"]
    assert (result.embedded_sources, result.reused_sources, result.deleted_sources) == (2, 1, 1)
    assert await contents(storage, first) == {1: "changed", 3: "source 3", 9: "added"}


@pytest.mark.parametrize("failure", ["count", "_copy_points", "_copy_indexes"])
async def test_failed_rollback_keeps_the_retained_manifest(storage, monkeypatch, failure):
    first, second = await migrate_twice(storage)
    before = await manifest(storage, first)
    target, name = (
        (await storage.get_client(), "count") if failure == "count" else (migration, failure)
    )
    error = AsyncMock(side_effect=RuntimeError("broken"))
    if failure == "count":
        error = AsyncMock(return_value=SimpleNamespace(count=99))
    monkeypatch.setattr(target, name, error)
    with pytest.raises(EmbeddingMigrationError, match="count does not match|broken"):
        await rollback_embedding_migration(storage, "corpus")
    assert await manifest(storage, first) == before
    assert await active_embedding_collection(storage, "corpus") == second


async def test_rejected_rollback_preserves_publication_evidence(storage, monkeypatch):
    first, second = await migrate_twice(storage)
    client = await storage.get_client()
    with monkeypatch.context() as patch:
        patch.setattr(client, "update_collection_aliases", AsyncMock(return_value=False))
        with pytest.raises(EmbeddingMigrationError, match="rejected"):
            await rollback_embedding_migration(storage, "corpus")
    assert await active_embedding_collection(storage, "corpus") == second
    assert (await manifest(storage, first))["published"] is True
    assert (await rollback_embedding_migration(storage, "corpus")).target_collection == first


async def test_rollback_rejects_unusable_targets(storage):
    with pytest.raises(EmbeddingMigrationError, match="no generation"):
        await rollback_embedding_migration(storage, "corpus")
    _, second = await migrate_twice(storage)
    for target, reason in (("corpus", "not a ready"), ("gone", "no longer"), (second, "already")):
        with pytest.raises(EmbeddingMigrationError, match=reason):
            await rollback_embedding_migration(storage, "corpus", target_collection=target)


# --- Inventory ---


async def test_filtered_inventory_counts_only_requested_generations(storage, monkeypatch):
    generation = await ensure_embedding_collection(storage, "corpus", embedder(), text)
    await ensure_embedding_collection(storage, "other", embedder(), text)
    client = await storage.get_client()
    count = AsyncMock(wraps=client.count)
    monkeypatch.setattr(client, "count", count)
    (info,) = await list_embedding_generations(storage, "corpus")
    assert info.collection == generation.physical_name
    count.assert_awaited_once_with(info.collection, exact=True)


async def test_list_and_prune_generations(storage):
    first, second = await migrate_twice(storage)
    third = (
        await run_embedding_migration(storage, "corpus", embedder("C"), text)
    ).target_collection
    building = (
        await run_embedding_migration(storage, "corpus", embedder("D"), text, build_only=True)
    ).target_collection
    await ensure_embedding_collection(storage, "other", embedder("A"), text)
    generations = await list_embedding_generations(storage, "corpus")
    assert {info.collection for info in generations} == {first, second, third, building}
    assert [info.collection for info in generations if info.active] == [third]
    assert generations[0].collection == third and generations[0].points == 4
    assert len(await list_embedding_generations(storage)) == 5

    async def prune(**kwargs: Any):
        return {info.collection for info in await prune_embedding_generations(storage, **kwargs)}

    existing = set(await storage.list_collections())
    assert await prune() == {first}
    assert await prune(keep_retained=0, include_building=True) == {first, second, building}
    async with hold_lock(storage):
        assert await prune(keep_retained=0, include_building=True, dry_run=False) == set()
    assert set(await storage.list_collections()) == existing
    client = await storage.get_client()
    await client.update_collection_aliases(
        change_aliases_operations=[
            CreateAliasOperation(
                create_alias=CreateAlias(collection_name=first, alias_name="pinned")
            )
        ]
    )
    assert await prune(
        logical_name="corpus", keep_retained=0, include_building=True, dry_run=False
    ) == {second, building}
    assert set(await storage.list_collections()) == existing - {second, building}
    with pytest.raises(ValueError, match="non-negative"):
        await prune(keep_retained=-1)


async def test_prune_keeps_builds_when_the_active_pointer_is_missing(storage):
    await migrate_twice(storage)
    await run_embedding_migration(storage, "corpus", embedder("C"), text, build_only=True)
    await drop_alias(storage)
    before = await storage.list_collections()
    removed = await prune_embedding_generations(
        storage, keep_retained=0, include_building=True, dry_run=False
    )
    assert removed == []
    assert await storage.list_collections() == before


async def test_prune_skips_an_index_if_alias_snapshots_disagree(storage, monkeypatch):
    first, _ = await migrate_twice(storage)
    client = await storage.get_client()
    before = await client.get_aliases()
    await rollback_embedding_migration(storage, "corpus")
    after = await client.get_aliases()
    assert await active_embedding_collection(storage, "corpus") == first

    # A stale alias read must not make the newly active generation look unused.
    monkeypatch.setattr(client, "get_aliases", AsyncMock(side_effect=[before, after]))
    assert await migration._prunable(storage, "corpus", 0, True) == []


async def test_prune_keeps_a_generation_pinned_during_inventory(storage, monkeypatch):
    first, _ = await migrate_twice(storage)
    client = await storage.get_client()
    get_aliases = client.get_aliases
    reads = 0

    async def pin_during_inventory():
        nonlocal reads
        reads += 1
        if reads == 3:
            await client.update_collection_aliases(
                change_aliases_operations=[
                    CreateAliasOperation(
                        create_alias=CreateAlias(collection_name=first, alias_name="pinned")
                    )
                ]
            )
        return await get_aliases()

    monkeypatch.setattr(client, "get_aliases", pin_during_inventory)
    assert await prune_embedding_generations(storage, keep_retained=0, dry_run=False) == []
    assert await storage.collection_exists(first)
    aliases = {a.alias_name: a.collection_name for a in (await get_aliases()).aliases}
    assert aliases["pinned"] == first


async def test_manifest_survives_indexer_metadata(storage):
    """Indexers store metadata that serializes the manifest to JSON."""
    first, second = await migrate_twice(storage)
    await storage.store_metadata(second, {"count": 1})
    raw = (await records(storage, second))[0].payload["embedding_generation"]
    assert json.loads(raw)["epoch"] == 2
    assert (await rollback_embedding_migration(storage, "corpus")).target_collection == first
    assert (await storage.get_metadata(first))["count"] == 1
