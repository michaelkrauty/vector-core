"""Migrating media sources across text-only and multimodal models, and media garbage collection."""

import asyncio
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import DeleteAlias, DeleteAliasOperation, PointStruct, SparseVector

from vector_core import cli, cli_commands
from vector_core.embeddings.client import EmbeddingClient, EmbeddingModalityError
from vector_core.embeddings.identity import EmbeddingIdentity
from vector_core.embeddings.media import (
    EMBEDDING_DORMANT_KEY,
    EMBEDDING_SOURCE_KEY,
    ImagePart,
    MediaStore,
    MultimodalInput,
    TextPart,
    build_embedding_source,
)
from vector_core.settings import settings
from vector_core.storage import embedding_migration as migration
from vector_core.storage.embedding_migration import (
    EmbeddingMigrationError,
    active_embedding_collection,
    embedding_collection_lock,
    plan_embedding_migration,
    rollback_embedding_migration,
    run_embedding_migration,
)
from vector_core.storage.embedding_sources import (
    resolve_shared_embedding_input,
    resolve_shared_embedding_text,
    stored_embedding_text,
)
from vector_core.storage.qdrant import QdrantStorage

TEXT_VECTOR = [1.0, 0.0, 0.0]
MEDIA_VECTOR = [0.0, 1.0, 0.0]
SPARSE = SparseVector(indices=[1, 2], values=[0.5, 0.25])


def new_storage() -> QdrantStorage:
    result = QdrantStorage(url="http://isolated.invalid", embedding_dim=2)
    result._client = AsyncQdrantClient(location=":memory:")
    return result


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MediaStore:
    monkeypatch.setattr(settings, "cache_dir", tmp_path / "cache")
    monkeypatch.setattr(settings, "shared_data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "embedding_auto_migrate", "always")
    return MediaStore(tmp_path / "data" / "media")


@pytest.fixture
async def storage(isolated):
    result = new_storage()
    yield result
    await result.close()


def embedder(model: str, *, image: bool = True) -> EmbeddingClient:
    """A client whose HTTP layer is fake, so media are still read from the store."""
    client = EmbeddingClient(
        model=model, dim=3, supported_modalities=("text", "image") if image else ("text",)
    )
    client.embed_single = AsyncMock(return_value=TEXT_VECTOR)  # type: ignore[method-assign]
    client.embed_all = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda texts, **kwargs: [TEXT_VECTOR for _ in texts]
    )
    client.discover_model_info = AsyncMock(return_value={"model": model})  # type: ignore[method-assign]
    client._post_embeddings = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda payload, count, name: [MEDIA_VECTOR] * count
    )
    return client


def media_urls(client: EmbeddingClient) -> list[str]:
    return [
        part["image_url"]["url"]
        for call in client._post_embeddings.await_args_list  # type: ignore[attr-defined]
        for part in call.args[0]["input"][0]["content"]
        if part["type"] == "image_url"
    ]


async def text(payload: dict[str, Any]) -> str:
    return str(payload["content"])


def media_payload(sha: str, caption: str = "caption") -> dict[str, Any]:
    item = MultimodalInput((TextPart(caption), ImagePart(sha, "image/png")))
    return {"type": "image", "content": caption, EMBEDDING_SOURCE_KEY: build_embedding_source(item)}


def media_point(point_id: int, sha: str, *, sparse: bool = True, dim: int = 2) -> PointStruct:
    vector: dict[str, Any] = {"dense": [0.0, 1.0] + [0.0] * (dim - 2)}
    if sparse:
        vector["sparse"] = SPARSE
    return PointStruct(id=point_id, vector=vector, payload=media_payload(sha))


async def put(storage: QdrantStorage, collection: str, *points: PointStruct) -> None:
    await (await storage.get_client()).upsert(collection, list(points), wait=True)


async def records(storage: QdrantStorage, collection: str) -> dict[Any, Any]:
    client = await storage.get_client()
    found, _ = await client.scroll(collection, with_payload=True, with_vectors=True, limit=100)
    return {record.id: record for record in found if record.id != 0}


async def seed(storage: QdrantStorage, store: MediaStore) -> tuple[str, str]:
    first, second = store.put(b"first image"), store.put(b"second image")
    await storage.create_collection("corpus", dense_dim=2)
    await put(
        storage,
        "corpus",
        PointStruct(
            id=1,
            vector={"dense": [1.0, 0.0], "sparse": SPARSE},
            payload={"type": "document", "content": "plain text"},
        ),
        media_point(2, first),
        media_point(3, second, sparse=False),
    )
    return first, second


def data_url(data: bytes) -> str:
    import base64  # noqa: PLC0415

    return f"data:image/png;base64,{base64.b64encode(data).decode()}"


def assert_live(record: Any, *, sparse: bool) -> None:
    assert record.vector["dense"] == pytest.approx(MEDIA_VECTOR)
    assert ("sparse" in record.vector) == sparse
    assert EMBEDDING_DORMANT_KEY not in record.payload
    assert EMBEDDING_SOURCE_KEY in record.payload


def assert_dormant(record: Any, *, sparse: bool) -> None:
    vector = record.vector or {}
    assert "dense" not in vector
    assert ("sparse" in vector) == sparse
    assert record.payload[EMBEDDING_DORMANT_KEY] is True
    assert record.payload[EMBEDDING_SOURCE_KEY]["parts"][1]["type"] == "image"


# --- Source resolution ---


async def test_shared_resolvers_distinguish_media_sources():
    payload = media_payload("a" * 64)
    item = await resolve_shared_embedding_input(payload)
    assert isinstance(item, MultimodalInput) and item.media_shas == {"a" * 64}
    assert await resolve_shared_embedding_input({"type": "fact", "content": "x"}) == "x"
    with pytest.raises(ValueError, match="multimodal"):
        await resolve_shared_embedding_text(payload)
    with pytest.raises(ValueError, match="both"):
        await resolve_shared_embedding_input({**payload, "embedding_text": "x"})
    with pytest.raises(ValueError, match="schema"):
        await resolve_shared_embedding_input({EMBEDDING_SOURCE_KEY: {"schema": 7}})


def test_stored_text_rejects_mixed_sources():
    payload = media_payload("a" * 64)
    assert stored_embedding_text(payload) is None
    for extra in ({"embedding_text": "x"}, {"embedding_text_field": "content"}):
        with pytest.raises(ValueError, match="both"):
            stored_embedding_text({**payload, **extra})


def test_embeddable_matches_the_client_rule(tmp_path: Path):
    text_item = MultimodalInput((TextPart("caption"),))
    image_item = MultimodalInput((TextPart("caption"), ImagePart("a" * 64, "image/png")))
    base = EmbeddingIdentity("m", None, "http://x.invalid", 3)
    vision = EmbeddingIdentity(
        "m", None, "http://x.invalid", 3, supported_modalities=("text", "image")
    )
    token_ids = EmbeddingIdentity(
        "m",
        None,
        "http://x.invalid",
        3,
        supported_modalities=("text", "image"),
        input_encoding="token_ids",
        tokenizer_fingerprint="b" * 64,
        tokenizer_implementation="tokenizers",
        tokenizer_version="1",
    )
    cases = [
        (base, text_item, False),
        (base, image_item, False),
        (vision, text_item, True),
        (vision, image_item, True),
        (token_ids, image_item, False),
    ]
    for identity, item, expected in cases:
        assert migration._embeddable(identity, item) is expected
        client = EmbeddingClient(
            model="m", dim=3, supported_modalities=identity.supported_modalities
        )
        client.input_encoding = identity.input_encoding
        if expected:
            client._check_multimodal([item])
        else:
            with pytest.raises(EmbeddingModalityError):
                client._check_multimodal([item])


# --- Migration ---


async def test_multimodal_to_multimodal_reembeds_from_the_store(storage, isolated):
    await seed(storage, isolated)
    client = embedder("A")
    result = await run_embedding_migration(storage, "corpus", client, text)
    points = await records(storage, result.target_collection)
    assert points[1].vector["dense"] == pytest.approx(TEXT_VECTOR)
    assert_live(points[2], sparse=True)
    assert_live(points[3], sparse=False)
    assert sorted(media_urls(client)) == sorted(
        [data_url(b"first image"), data_url(b"second image")]
    )
    assert points[2].payload == media_payload(
        points[2].payload[EMBEDDING_SOURCE_KEY]["parts"][1]["sha256"]
    )

    again = embedder("B")
    second = await run_embedding_migration(storage, "corpus", again, text)
    assert_live((await records(storage, second.target_collection))[2], sparse=True)
    assert len(media_urls(again)) == 2


@pytest.mark.parametrize("image", [True, False])
async def test_finalizer_accepts_media_without_sparse_and_ignores_metadata(
    storage, isolated, image
):
    await seed(storage, isolated)

    async def finalize(target):
        client = await storage.get_client()
        await client.delete_vectors(target, ["dense", "sparse"], points=[0])

    result = await run_embedding_migration(
        storage, "corpus", embedder("A", image=image), text, finalize_candidate=finalize
    )
    points = await records(storage, result.target_collection)
    check = assert_live if image else assert_dormant
    check(points[3], sparse=False)


async def test_finalizer_cannot_exempt_live_media_by_marking_it_dormant(storage, isolated):
    await seed(storage, isolated)

    async def finalize(target):
        client = await storage.get_client()
        await client.delete_vectors(target, ["dense"], points=[3])
        await client.set_payload(target, {EMBEDDING_DORMANT_KEY: True}, points=[3])

    with pytest.raises(EmbeddingMigrationError, match="dormant"):
        await run_embedding_migration(
            storage, "corpus", embedder("A"), text, finalize_candidate=finalize
        )
    assert await active_embedding_collection(storage, "corpus") == "corpus"


async def test_dormant_count_includes_media_added_during_the_build(storage, isolated, monkeypatch):
    sha, _ = await seed(storage, isolated)
    original = migration._copy_points
    added = [5, 4]  # One after the build, and one after the pass that precedes the lock

    async def copy(*args, **kwargs):
        stats = await original(*args, **kwargs)
        if added:
            await put(storage, "corpus", media_point(added.pop(), sha))
        return stats

    monkeypatch.setattr(migration, "_copy_points", copy)
    result = await run_embedding_migration(storage, "corpus", embedder("T", image=False), text)
    points = await records(storage, result.target_collection)
    for point_id in (2, 3, 4, 5):
        assert_dormant(points[point_id], sparse=point_id != 3)
    assert (result.embedded_sources, result.dormant_sources) == (1, 4)


async def test_text_only_target_keeps_media_dormant_then_revives_it(storage, isolated):
    await seed(storage, isolated)
    await run_embedding_migration(storage, "corpus", embedder("A"), text)
    text_only = embedder("T", image=False)
    plan = await plan_embedding_migration(storage, "corpus", text_only, text)
    assert (plan.media_sources, plan.dormant_media_sources, plan.missing_sources) == (2, 2, 0)

    dormant = await run_embedding_migration(storage, "corpus", text_only, text)
    points = await records(storage, dormant.target_collection)
    assert points[1].vector["dense"] == pytest.approx(TEXT_VECTOR)
    assert_dormant(points[2], sparse=True)
    assert_dormant(points[3], sparse=False)
    text_only._post_embeddings.assert_not_awaited()  # type: ignore[attr-defined]
    assert (dormant.embedded_sources, dormant.dormant_sources) == (1, 2)

    vision = embedder("B")
    plan = await plan_embedding_migration(storage, "corpus", vision, text)
    assert (plan.media_sources, plan.dormant_media_sources) == (2, 0)
    revived = await run_embedding_migration(storage, "corpus", vision, text)
    points = await records(storage, revived.target_collection)
    assert_live(points[2], sparse=True)
    assert_live(points[3], sparse=False)


async def test_same_space_modality_upgrade_revives_the_active_collection(storage, isolated):
    await seed(storage, isolated)
    # Enabling images keeps the document space, so only the dormant sources demand a build.
    await run_embedding_migration(storage, "corpus", embedder("A", image=False), text)
    vision = embedder("A")
    plan = await plan_embedding_migration(storage, "corpus", vision, text)
    assert plan.needs_migration and (plan.media_sources, plan.dormant_media_sources) == (2, 0)
    result = await run_embedding_migration(storage, "corpus", vision, text)
    assert result.state == "published"
    points = await records(storage, result.target_collection)
    assert_live(points[2], sparse=True)
    assert_live(points[3], sparse=False)
    again = await run_embedding_migration(storage, "corpus", embedder("A"), text)
    assert again.state == "unchanged"
    assert not (
        await plan_embedding_migration(storage, "corpus", embedder("A"), text)
    ).needs_migration


@pytest.mark.parametrize("upgrade", [True, False])
async def test_resumed_build_follows_the_target_modalities(storage, isolated, upgrade):
    await seed(storage, isolated)
    built = await run_embedding_migration(
        storage, "corpus", embedder("A", image=not upgrade), text, build_only=True
    )
    result = await run_embedding_migration(storage, "corpus", embedder("A", image=upgrade), text)
    assert result.target_collection == built.target_collection
    assert (result.embedded_sources, result.dormant_sources) == ((2, 0) if upgrade else (0, 2))
    points = await records(storage, result.target_collection)
    check = assert_live if upgrade else assert_dormant
    check(points[2], sparse=True)
    check(points[3], sparse=False)


async def test_live_media_writes_are_caught_up(storage, isolated):
    _, second = await seed(storage, isolated)
    third = isolated.put(b"third image")
    client = embedder("A")
    written = False

    async def embed(payload: dict[str, Any], count: int, name: str) -> list[list[float]]:
        nonlocal written
        if not written:
            written = True
            async with embedding_collection_lock(storage, "corpus"):
                await put(storage, "corpus", media_point(4, third), media_point(2, second))
        return [MEDIA_VECTOR] * count

    client._post_embeddings.side_effect = embed  # type: ignore[attr-defined]
    result = await run_embedding_migration(storage, "corpus", client, text, copy_batch_points=1)
    points = await records(storage, result.target_collection)
    assert set(points) == {1, 2, 3, 4}
    assert_live(points[4], sparse=True)
    assert points[2].payload[EMBEDDING_SOURCE_KEY]["parts"][1]["sha256"] == second
    assert data_url(b"third image") in media_urls(client)


async def test_rollback_reembeds_or_keeps_dormant_by_target(storage, isolated):
    await seed(storage, isolated)
    vision = await run_embedding_migration(storage, "corpus", embedder("A"), text)
    dormant = await run_embedding_migration(storage, "corpus", embedder("T", image=False), text)
    added = isolated.put(b"added image")
    # A writer bound to the text-only generation stores the new image dormant.
    new_point = PointStruct(
        id=5,
        vector={"sparse": SPARSE},
        payload={**media_payload(added), EMBEDDING_DORMANT_KEY: True},
    )
    async with embedding_collection_lock(storage, "corpus"):
        await put(storage, dormant.target_collection, new_point)
    # The vision generation must embed the new image, so an embedder is required.
    with pytest.raises(EmbeddingMigrationError, match="embedder"):
        await rollback_embedding_migration(storage, "corpus", text_resolver=text)
    client = embedder("A")
    result = await rollback_embedding_migration(
        storage, "corpus", embedder=client, text_resolver=text
    )
    assert result.target_collection == vision.target_collection
    assert (result.embedded_sources, result.reused_sources) == (1, 3)
    points = await records(storage, vision.target_collection)
    assert_live(points[5], sparse=True)
    assert_live(points[2], sparse=True)

    # Rolling forward to the text-only generation copies new media dormant, with no embedder.
    newer = isolated.put(b"newer image")
    async with embedding_collection_lock(storage, "corpus"):
        await put(storage, vision.target_collection, media_point(6, newer, dim=3))
    forward = await rollback_embedding_migration(storage, "corpus", text_resolver=text)
    assert forward.target_collection == dormant.target_collection
    assert await active_embedding_collection(storage, "corpus") == dormant.target_collection
    points = await records(storage, dormant.target_collection)
    assert_dormant(points[5], sparse=True)
    assert_dormant(points[6], sparse=True)


@pytest.mark.parametrize("change", ["changed", "removed"])
async def test_missing_alias_check_never_overwrites_dormant_media(storage, isolated, change):
    await seed(storage, isolated)
    client = embedder("T", image=False)
    target = (await run_embedding_migration(storage, "corpus", client, text)).target_collection
    qdrant = await storage.get_client()
    value = dict((await storage.get_metadata(target) or {})["embedding_generation"])
    del value["alias_pending"]
    await qdrant.set_payload(target, {"embedding_generation": value}, points=[0])
    await qdrant.update_collection_aliases(
        [DeleteAliasOperation(delete_alias=DeleteAlias(alias_name="corpus__active"))]
    )
    if change == "removed":
        await qdrant.delete(target, points_selector=[2], wait=True)
    else:
        newer = {**media_payload(isolated.put(b"newer image")), EMBEDDING_DORMANT_KEY: True}
        await put(storage, target, PointStruct(id=2, vector={"sparse": SPARSE}, payload=newer))
    before = await records(storage, target)
    with pytest.raises(EmbeddingMigrationError, match="corpus__active"):
        await run_embedding_migration(storage, "corpus", client, text)
    assert await records(storage, target) == before


async def test_failed_rollback_without_embedder_leaves_the_target_untouched(storage, isolated):
    await seed(storage, isolated)
    retained = await run_embedding_migration(storage, "corpus", embedder("T", image=False), text)
    active = await run_embedding_migration(storage, "corpus", embedder("A"), text)
    # More dormant-bound media than one copy window, then a text change needing an embedder.
    new_media = [media_point(i, isolated.put(f"image {i}".encode()), dim=3) for i in range(10, 30)]
    changed = PointStruct(
        id=40,
        vector={"dense": TEXT_VECTOR, "sparse": SPARSE},
        payload={"type": "document", "content": "needs embedding"},
    )
    async with embedding_collection_lock(storage, "corpus"):
        await put(storage, active.target_collection, *new_media, changed)
    before = await records(storage, retained.target_collection)
    with pytest.raises(EmbeddingMigrationError, match="embedder"):
        await rollback_embedding_migration(storage, "corpus", text_resolver=text)
    assert await records(storage, retained.target_collection) == before
    assert await active_embedding_collection(storage, "corpus") == active.target_collection


# --- Media garbage collection ---


def test_media_gc_keeps_blobs_of_retained_generations(
    isolated, tmp_path: Path, monkeypatch, capsys
):
    storage = new_storage()
    old_time = 1_000_000.0

    async def build() -> dict[str, str]:
        first, second = await seed(storage, isolated)
        await run_embedding_migration(storage, "corpus", embedder("A"), text)
        latest = await run_embedding_migration(storage, "corpus", embedder("B"), text)
        replacement = isolated.put(b"replacement image")
        async with embedding_collection_lock(storage, "corpus"):
            await put(storage, latest.target_collection, media_point(2, replacement, dim=3))
        return {"first": first, "second": second, "replacement": replacement}

    blobs = asyncio.run(build())
    blobs["orphan"] = isolated.put(b"orphan image")
    blobs["recent"] = isolated.put(b"recent orphan")
    for name, sha in blobs.items():
        if name != "recent":
            os.utime(isolated.path_for(sha), (old_time, old_time))
    storage.close = AsyncMock()  # type: ignore[method-assign]
    monkeypatch.setattr(cli_commands.backend, "QdrantStorage", lambda **kwargs: storage)
    argv = ["media", "gc", "--json", "--data-dir", str(tmp_path / "data")]

    assert cli.main(argv) == 0
    dry = json.loads(capsys.readouterr().out)
    assert (dry["deleted"], dry["dry_run"], dry["kept_recent"]) == ([blobs["orphan"]], True, 1)
    assert dry["referenced"] == 3 and dry["total_blobs"] == 5
    assert isolated.exists(blobs["orphan"])

    assert cli.main([*argv, "--apply", "--days", "0.5"]) == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["deleted"] == [blobs["orphan"]] and applied["applied"] is True
    assert not isolated.exists(blobs["orphan"])
    # "first" is referenced only by the retained generations the active one replaced.
    for name in ("first", "second", "replacement", "recent"):
        assert isolated.exists(blobs[name]), name
    asyncio.run(storage._client.close())  # type: ignore[union-attr]


def test_media_gc_rejects_abbreviations_and_negative_days(capsys):
    for argv in (
        ["media", "gc", "--app"],
        ["media", "gc", "--days", "-1"],
        ["media", "gc", "--days", "nan"],
        ["media", "gc", "--days", "inf"],
    ):
        with pytest.raises(SystemExit):
            cli.main(argv)
    capsys.readouterr()


@pytest.mark.parametrize("upgrade_via", ["migrate", "ensure"])
async def test_same_space_modality_upgrade_persists_for_later_rollback(
    storage, isolated, upgrade_via
):
    text_only_a = embedder("A", image=False)
    multimodal_a = embedder("A", image=True)
    text_only_b = embedder("B", image=False)

    gen_a = await migration.ensure_embedding_collection(storage, "corpus", text_only_a, text)
    async with embedding_collection_lock(storage, "corpus"):
        await put(
            storage,
            gen_a.physical_name,
            PointStruct(
                id=1,
                vector={"dense": TEXT_VECTOR, "sparse": SPARSE},
                payload={"type": "document", "content": "hello"},
            ),
        )

    # Enable images on the same document space with no dormant media yet.
    if upgrade_via == "migrate":
        res = await run_embedding_migration(storage, "corpus", multimodal_a, text)
        assert res.state == "unchanged"
    else:
        bound = await migration.ensure_embedding_collection(storage, "corpus", multimodal_a, text)
        assert bound.physical_name == gen_a.physical_name

    manifest = migration._parse_manifest(await storage.get_metadata(gen_a.physical_name))
    assert manifest is not None
    assert manifest.identity.supports_modality("image")

    # Store a live image point in the upgraded generation, migrate to text-only B, then roll back.
    sha = isolated.put(b"upgraded-gen-image")
    async with embedding_collection_lock(storage, "corpus"):
        await put(
            storage,
            gen_a.physical_name,
            PointStruct(
                id=2,
                vector={"dense": MEDIA_VECTOR, "sparse": SPARSE},
                payload={
                    "type": "doc_image",
                    EMBEDDING_SOURCE_KEY: build_embedding_source(
                        MultimodalInput((TextPart("diagram"), ImagePart(sha, "image/jpeg")))
                    ),
                },
            ),
        )

    migrated_b = await run_embedding_migration(storage, "corpus", text_only_b, text)
    assert migrated_b.state == "published"
    assert migrated_b.dormant_sources == 1

    rolled = await rollback_embedding_migration(storage, "corpus", embedder=multimodal_a)
    assert rolled.target_collection == gen_a.physical_name
    client = await storage.get_client()
    points = await client.retrieve(
        gen_a.physical_name, ids=[2], with_vectors=True, with_payload=True
    )
    assert len(points) == 1
    assert not (points[0].payload or {}).get(EMBEDDING_DORMANT_KEY)
    assert isinstance(points[0].vector, dict) and "dense" in points[0].vector
