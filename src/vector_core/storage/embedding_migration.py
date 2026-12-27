"""Reversible dense-index migration with immutable physical collection targets.

    async with embedding_collection_lock(storage, logical_name):
        generation = await ensure_embedding_collection(
            storage, logical_name, embedder, resolve_text, lock_held=True,
        )
        # Keep this lock through writes; never send vectors to the discovery alias.
        await storage.upsert_batch(generation.physical_name, points)

All cooperating writers must share the lock directory. Legacy binaries and
writers on other machines do not participate in this local locking protocol.
"""

import asyncio
import hashlib
import logging
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit
from uuid import uuid4
from weakref import WeakKeyDictionary

from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    FieldCondition,
    Filter,
    FilterSelector,
    HasIdCondition,
    HasVectorCondition,
    IsEmptyCondition,
    MatchAny,
    MatchValue,
    PayloadField,
    PayloadSchemaType,
    PointsList,
    PointStruct,
    Range,
    SparseVector,
    WriteOrdering,
)

from vector_core.embeddings.client import EmbeddingClient, EmbeddingSpan
from vector_core.embeddings.identity import EmbeddingIdentity
from vector_core.embeddings.media import (
    EMBEDDING_DORMANT_KEY,
    EMBEDDING_SOURCE_KEY,
    MultimodalInput,
    accepts_multimodal,
    extract_media_shas,
)
from vector_core.settings import settings
from vector_core.storage.embedding_fragments import (
    FRAGMENT_KEY,
    ChildPayload,
    Vectorize,
    fragment_id,
    fragment_marker,
    fragment_point,
    source_hash,
)
from vector_core.storage.embedding_sources import resolve_shared_embedding_text as _resolve_shared
from vector_core.storage.embedding_sources import stored_embedding_input, stored_embedding_text
from vector_core.storage.fragment_recovery import _delete_ids, _settle
from vector_core.storage.qdrant import PayloadIndexSchema, QdrantStorage, sparse_indices
from vector_core.utils.locking import async_file_lock

logger = logging.getLogger(__name__)
# Separate, so the operator command can silence what it prints from the plan itself
_plan_logger = logger.getChild("plan")

EMBEDDING_TEXT_KEY = "embedding_text"
EMBEDDING_TEXT_FIELD_KEY = "embedding_text_field"
GENERATION_METADATA_KEY = "embedding_generation"
_MAX_UPSERT_BYTES = 30 * 1024 * 1024
# Bounds the source text one copy window expands into fragments.
_MAX_WINDOW_CHARS = 8 * 1024 * 1024
_PAGE_SOURCES = 64
# Unlocked passes that embed what writers changed during a build
_MAX_CATCH_UP_PASSES = 3
_MANIFEST_SCHEMA = 2
_MAX_SUPERSEDED = 32
TextResolver = Callable[[dict[str, Any]], Awaitable[str | None]]
AutoMigrate = Literal["always", "auto", "never"]
CandidateFinalizer = Callable[[str], Awaitable[None]]


class EmbeddingMigrationError(RuntimeError):
    """An index cannot safely be bound to the requested embedding space."""


class _MissingAliasError(EmbeddingMigrationError):
    """A generation was published, but the alias that should name it is gone."""


@dataclass(frozen=True)
class CollectionGeneration:
    logical_name: str
    physical_name: str
    identity: EmbeddingIdentity
    migrated: bool


@dataclass(frozen=True)
class MigrationPlan:
    """What a migration would do, from a read-only inspection."""

    logical_name: str
    source_collection: str | None
    source_identity: EmbeddingIdentity | None
    target_identity: EmbeddingIdentity
    needs_migration: bool
    total_sources: int
    total_chars: int
    missing_sources: int
    resumable_collection: str | None
    resumable_sources: int
    reverts_superseded: bool
    model_info: dict[str, Any] | None
    media_sources: int = 0
    # Media sources the target cannot embed, copied without a dense vector.
    dormant_media_sources: int = 0
    # Sources whose fragment group is damaged or incomplete, and derived fragments
    # that no source accounts for. Publishing fails while there are any.
    invalid_lineage_sources: int = 0
    orphaned_fragments: int = 0
    # Text sources without a sparse vector, which a copy retains. Publishing fails too.
    missing_sparse_sources: int = 0

    @property
    def blockers(self) -> list[str]:
        """What makes publishing fail, however long the build before it takes."""
        found = []
        if self.missing_sources:
            found.append(
                f"{self.missing_sources} sources have no recoverable text; publishing fails "
                "unless a finalizer rebuilds them"
            )
        if self.invalid_lineage_sources or self.orphaned_fragments:
            found.append(
                f"{self.invalid_lineage_sources} sources and {self.orphaned_fragments} derived "
                "fragments have invalid lineage; publishing fails until they are indexed again"
            )
        if self.missing_sparse_sources:
            found.append(
                f"{self.missing_sparse_sources} sources have no sparse vector; publishing fails "
                "until they are indexed again"
            )
        return found


@dataclass(frozen=True)
class MigrationProgress:
    logical_name: str
    target_collection: str
    stage: Literal["build", "catch_up"]
    copied_sources: int
    total_sources: int


ProgressCallback = Callable[[MigrationProgress], None]


@dataclass(frozen=True)
class MigrationResult:
    """The outcome of a migration or rollback; counts are canonical source points."""

    logical_name: str
    source_collection: str | None
    target_collection: str
    identity: EmbeddingIdentity
    state: Literal["unchanged", "built", "published"]
    epoch: int
    embedded_sources: int = 0
    reused_sources: int = 0
    deleted_sources: int = 0
    # Media sources copied without a dense vector, which the target cannot embed.
    dormant_sources: int = 0


@dataclass(frozen=True)
class GenerationInfo:
    """One physical generation. ``identity`` is None when its manifest is not understood."""

    collection: str
    logical_name: str
    state: str
    active: bool
    identity: EmbeddingIdentity | None
    points: int
    epoch: int
    source_collection: str | None
    previous_collection: str | None
    copied_sources: int
    total_sources: int
    updated_at: str | None


@dataclass(frozen=True)
class _Manifest:
    logical_name: str | None
    identity: EmbeddingIdentity
    state: str | None
    source: str | None
    epoch: int
    previous_collection: str | None
    superseded: tuple[str, ...]
    copied_sources: int
    total_sources: int
    # The first publication of an index is recorded, but not yet that its alias exists.
    alias_pending: bool = False


_bindings: WeakKeyDictionary[EmbeddingClient, dict[tuple[str, str], CollectionGeneration]] = (
    WeakKeyDictionary()
)
_held_locks: ContextVar[tuple[tuple[object, str], ...]] = ContextVar("embedding_locks", default=())


def _alias_name(logical_name: str) -> str:
    return f"{logical_name}__active"


def _storage_scope(url: str) -> str:
    parsed = urlsplit(url.rstrip("/"))
    host = (parsed.hostname or "").lower()
    if host in {"localhost", "127.0.0.1", "::1"}:
        host = "loopback"
    scheme = parsed.scheme.lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    return f"{scheme}://{host}:{port}{parsed.path.rstrip('/')}"


def _lock_dir() -> Path:
    return settings.cache_dir / "embedding-migration-locks"


def _lock_scope(storage: QdrantStorage, logical_name: str) -> str:
    return hashlib.sha256(f"{_storage_scope(storage.url)}\0{logical_name}".encode()).hexdigest()


@asynccontextmanager
async def embedding_collection_lock(
    storage: QdrantStorage, logical_name: str
) -> AsyncIterator[None]:
    """Serialize migration and complete write operations for a logical index."""
    scope = _lock_scope(storage, logical_name)
    owner = (asyncio.current_task(), scope)
    if owner in _held_locks.get():
        yield
        return
    async with async_file_lock(
        scope,
        timeout=max(settings.file_lock_timeout, 3600.0),
        lock_dir=_lock_dir(),
    ):
        token = _held_locks.set((*_held_locks.get(), owner))
        try:
            yield
        finally:
            _held_locks.reset(token)


def _raw_manifest(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    manifest = (metadata or {}).get(GENERATION_METADATA_KEY)
    return manifest if isinstance(manifest, dict) else None


def _is_not_found(error: Exception) -> bool:
    """Whether Qdrant, remote or in memory, reported a missing collection."""
    if isinstance(error, UnexpectedResponse):
        return error.status_code == 404
    return isinstance(error, ValueError) and "not found" in str(error)


async def _active_alias(client: Any, logical_name: str) -> str | None:
    for alias in (await client.get_aliases()).aliases:
        if alias.alias_name == _alias_name(logical_name):
            return cast(str, alias.collection_name)
    return None


async def active_embedding_collection(storage: QdrantStorage, logical_name: str) -> str | None:
    """Read the discovery pointer, falling back to an untouched legacy collection.

    Raises when a generation was published but its pointer is gone, as any
    legacy collection could be stale and a new index would be empty. A first
    publication counts from its manifest on, before the pointer exists: every
    writer has left the legacy collection by then, so the generation is current
    whether its alias change is under way, was interrupted or went unconfirmed.
    """
    client = await storage.get_client()
    if active := await _active_alias(client, logical_name):
        return active
    pending = None
    for name in await storage.list_collections(prefix="vcgen_"):
        try:
            manifest = _raw_manifest(await storage.get_metadata(name))
        except Exception as error:
            if _is_not_found(error):  # Deleted since it was listed.
                continue
            raise
        # Ready alone does not imply that an alias change was attempted.
        if (
            manifest is not None
            and manifest.get("logical_name") == logical_name
            and manifest.get("state") == "ready"
            and manifest.get("published", manifest.get("schema") in (None, 1))
        ):
            # It may have been published since the first look.
            if active := await _active_alias(client, logical_name):
                return active
            if manifest.get("alias_pending") and pending is None:
                pending = name
                continue
            raise _MissingAliasError(
                f"Alias {_alias_name(logical_name)!r} is missing, but generation {name!r} exists "
                f"for {logical_name!r}; refusing to use a stale or empty index instead. "
                "Restore the alias, or delete the generation to start over. If its first "
                "publication was interrupted, `vector-core-embed migrate` finishes that."
            )
    if pending is not None:
        return pending
    return logical_name if await storage.collection_exists(logical_name) else None


def _parse_manifest(metadata: dict[str, Any] | None) -> _Manifest | None:
    """Read a manifest of any known schema; None means there is no usable manifest.

    An unknown schema or identity comes from a newer version. Treating it as
    unmanaged would migrate a newer index backward, so it raises instead.
    """
    manifest = _raw_manifest(metadata)
    if manifest is None:
        return None
    schema = manifest.get("schema")
    if schema is not None and (type(schema) is not int or not 1 <= schema <= _MANIFEST_SCHEMA):
        raise EmbeddingMigrationError(
            f"Unknown embedding generation manifest schema {schema!r}; upgrade vector-core"
        )
    try:
        return _Manifest(
            logical_name=manifest.get("logical_name"),
            identity=EmbeddingIdentity.from_dict(manifest["identity"]),
            state=manifest.get("state"),
            source=manifest.get("source"),
            epoch=int(manifest.get("epoch", 1)),
            previous_collection=manifest.get("previous_collection"),
            superseded=tuple(manifest.get("superseded_fingerprints", ())),
            copied_sources=int(manifest.get("copied_sources", 0)),
            total_sources=int(manifest.get("total_sources", 0)),
            alias_pending=bool(manifest.get("alias_pending")),
        )
    except (KeyError, TypeError, ValueError) as error:
        if schema is None:
            return None
        raise EmbeddingMigrationError(
            f"Unrecognized embedding generation manifest: {error}"
        ) from error


def _is_ready(manifest: _Manifest | None, identity: EmbeddingIdentity) -> bool:
    return (
        manifest is not None
        and manifest.state == "ready"
        and manifest.identity.matches_document_space(identity)
    )


async def _verify_generation(storage: QdrantStorage, generation: CollectionGeneration) -> _Manifest:
    client = await storage.get_client()
    info = await client.get_collection(generation.physical_name)
    vectors = info.config.params.vectors
    dense = vectors.get("dense") if isinstance(vectors, dict) else None
    if dense is None or dense.size != generation.identity.dimension:
        raise EmbeddingMigrationError(
            "Collection generation has an incompatible dense vector schema"
        )
    manifest = _parse_manifest(await storage.get_metadata(generation.physical_name))
    if (
        manifest is None
        or not _is_ready(manifest, generation.identity)
        or manifest.logical_name != generation.logical_name
    ):
        raise EmbeddingMigrationError("Collection generation is incomplete or has invalid identity")
    return manifest


def _capabilities_need_upgrade(stored: EmbeddingIdentity, target: EmbeddingIdentity) -> bool:
    added_modalities = set(target.supported_modalities) - set(stored.supported_modalities)
    added_preprocessing = (
        stored.media_preprocessing is None and target.media_preprocessing is not None
    )
    return bool(added_modalities or added_preprocessing)


async def _persist_upgraded_capabilities(
    storage: QdrantStorage,
    collection: str,
    active: _Manifest,
    identity: EmbeddingIdentity,
) -> None:
    """Record newly enabled modalities on an active generation in the same document space."""
    if not _capabilities_need_upgrade(active.identity, identity):
        return
    upgraded = replace(
        active.identity,
        supported_modalities=(
            *active.identity.supported_modalities,
            *identity.supported_modalities,
        ),
        media_preprocessing=(
            active.identity.media_preprocessing
            if active.identity.media_preprocessing is not None
            else identity.media_preprocessing
        ),
    )
    await _update_manifest(storage, collection, identity=upgraded.to_dict())


def _cutover_fields(
    source: str | None, active: _Manifest | None, identity: EmbeddingIdentity
) -> dict[str, Any]:
    """Manifest fields of the generation that replaces ``source``."""
    superseded: list[str] = []
    if active is not None:
        superseded = [*active.superseded, active.identity.document_fingerprint]
        superseded = list(dict.fromkeys(reversed(superseded)))[::-1]  # Keep the latest mention.
    return {
        "epoch": (active.epoch if active else 0) + 1,
        "previous_collection": source,
        "superseded_fingerprints": [
            value for value in superseded if value != identity.document_fingerprint
        ][-_MAX_SUPERSEDED:],
    }


async def _write_manifest(
    storage: QdrantStorage,
    generation: CollectionGeneration,
    source: str | None,
    metadata: dict[str, Any],
    state: str,
    **fields: Any,
) -> None:
    client = await storage.get_client()
    payload = dict(metadata)
    payload.update(
        type="__metadata__",
        embedding_generation={
            "schema": _MANIFEST_SCHEMA,
            "logical_name": generation.logical_name,
            "identity": generation.identity.to_dict(),
            "source": source,
            "state": state,
            "updated_at": datetime.now(UTC).isoformat(),
            **fields,
        },
    )
    await client.upsert(
        generation.physical_name,
        [
            PointStruct(
                id=0,
                vector={
                    "dense": [0.0] * generation.identity.dimension,
                    "sparse": SparseVector(indices=[], values=[]),
                },
                payload=payload,
            )
        ],
        wait=True,
        ordering=WriteOrdering.STRONG,
    )


async def _update_manifest(storage: QdrantStorage, collection: str, **fields: Any) -> None:
    manifest = _raw_manifest(await storage.get_metadata(collection))
    if manifest is None:
        raise EmbeddingMigrationError("Collection generation has no manifest")
    client = await storage.get_client()
    await client.set_payload(
        collection,
        {
            GENERATION_METADATA_KEY: {
                **manifest,
                "updated_at": datetime.now(UTC).isoformat(),
                **fields,
            }
        },
        points=[0],
        wait=True,
        ordering=WriteOrdering.STRONG,
    )


_DERIVED = FieldCondition(key=f"{FRAGMENT_KEY}.index", range=Range(gt=0))
_METADATA = FieldCondition(key="type", match=MatchValue(value="__metadata__"))
_DORMANT = FieldCondition(key=EMBEDDING_DORMANT_KEY, match=MatchValue(value=True))
# Only unfragmented media can omit sparse vectors or be dormant. Its source
# is validated when comparing copies and when inspecting a finalizer's output.
_MEDIA = Filter(
    must=[IsEmptyCondition(is_empty=PayloadField(key=FRAGMENT_KEY))],
    must_not=[IsEmptyCondition(is_empty=PayloadField(key=EMBEDDING_SOURCE_KEY))],
)
_MISSING_VECTORS = Filter(
    must_not=[HasIdCondition(has_id=[0])],
    should=[
        Filter(must_not=[HasVectorCondition(has_vector="dense"), Filter(must=[_MEDIA, _DORMANT])]),
        Filter(must_not=[HasVectorCondition(has_vector="sparse"), _MEDIA]),
    ]
)


async def _incomplete_groups(storage: QdrantStorage, target: str) -> set[int | str]:
    """Mark whole groups for repair without deleting points or fetching dense vectors."""
    records = storage.scroll_records(target, [_MISSING_VECTORS], payload_fields=[FRAGMENT_KEY])
    return {_source_id(record) async for record in records}


async def _count_sources(client: Any, collection: str | None) -> int:
    if collection is None:
        return 0
    result = await client.count(
        collection, count_filter=Filter(must_not=[_DERIVED, _METADATA]), exact=True
    )
    return cast(int, result.count)


async def _source_pages(
    storage: QdrantStorage, collection: str, *, with_vectors: list[str] | bool = False
) -> AsyncIterator[list[Any]]:
    """Scroll canonical source points, without derived fragments or metadata.

    A scan can outlast a connection, so every page asks for the current client.
    """
    offset = None
    while True:
        client = await storage.get_client()
        records, offset = await client.scroll(
            collection,
            limit=_PAGE_SOURCES,
            offset=offset,
            scroll_filter=Filter(must_not=[_DERIVED]),
            with_payload=True,
            with_vectors=with_vectors,
        )
        page = []
        for record in records:
            is_metadata = (record.payload or {}).get("type") == "__metadata__"
            if record.id == 0:
                if not is_metadata:
                    raise EmbeddingMigrationError("Reserved point ID 0 contains source data")
                continue
            if is_metadata:
                raise EmbeddingMigrationError("Unexpected metadata point outside reserved ID 0")
            page.append(record)
        yield page
        if offset is None:
            return


class _EmbedderRequiredError(EmbeddingMigrationError):
    """A copy without an embedder found source points that need embedding."""


@dataclass
class _CopyStats:
    points: int = 0
    embedded: int = 0
    reused: int = 0
    dormant: int = 0
    source_ids: set[int | str] = field(default_factory=set)


@dataclass
class _PendingCopy:
    record: Any
    payload: dict[str, Any]
    text: str
    sparse: SparseVector | dict[str, Any] | None
    replaces: bool
    media: MultimodalInput | None = None


def _embeddable(identity: EmbeddingIdentity, item: MultimodalInput) -> bool:
    """Whether a generation can embed a media source; the client applies the same rule."""
    return accepts_multimodal(
        identity.supported_modalities, identity.input_encoding, item.modalities
    )


def _copy_fits_space(copy: Any, media: MultimodalInput | None, identity: EmbeddingIdentity) -> bool:
    """Whether a target copy is dormant exactly when this generation cannot embed it.

    Generations of one document space can differ in modalities, so a resumed
    or rolled-back copy may need reviving or retiring.
    """
    dormant = bool((copy.payload or {}).get(EMBEDDING_DORMANT_KEY))
    if media is None:
        return not dormant
    if not _embeddable(identity, media):
        return dormant
    return not dormant and isinstance(copy.vector, dict) and copy.vector.get("dense") is not None


async def _has_revivable_media(client: Any, collection: str, identity: EmbeddingIdentity) -> bool:
    """Whether a collection holds dormant media sources that ``identity`` can embed."""
    if not accepts_multimodal(identity.supported_modalities, identity.input_encoding, ()):
        return False
    offset = None
    while True:
        records, offset = await client.scroll(
            collection,
            limit=256,
            offset=offset,
            scroll_filter=Filter(must=[_DORMANT]),
            with_payload=True,
            with_vectors=False,
        )
        for record in records:
            try:
                item = stored_embedding_input(dict(record.payload or {}))
            except ValueError:
                continue  # A migration fails closed on it; it cannot be revived.
            if item is not None and _embeddable(identity, item):
                return True
        if offset is None:
            return False


@dataclass
class _WindowEmbedder:
    """Hand one source's share of an embedded window to fragment_point()."""

    spans: list[EmbeddingSpan]
    vectors: list[list[float]]

    def split_text(self, text: str, *, role: str) -> list[EmbeddingSpan]:
        return self.spans

    async def embed_all(self, texts: list[str], *, role: str) -> list[list[float]]:
        return self.vectors


def _sparse_values(vector: Any) -> dict[int, float] | None:
    sparse = vector.get("sparse") if isinstance(vector, dict) else None
    if isinstance(sparse, dict):
        sparse = SparseVector.model_validate(sparse)
    if not isinstance(sparse, SparseVector):
        return None
    return dict(zip(sparse.indices, sparse.values, strict=True))


def _same_source(payload: dict[str, Any], existing: dict[str, Any]) -> bool:
    """Whether a prepared source payload equals an existing copy of it."""
    # Dormancy describes a copy's embedding space, not its source.
    ignored = {FRAGMENT_KEY, EMBEDDING_DORMANT_KEY}
    ours = {key: value for key, value in payload.items() if key not in ignored}
    theirs = {key: value for key, value in existing.items() if key not in ignored}
    if "embedding_text_source" in ours and stored_embedding_text(theirs) is None:
        # Rolling back: the later copy retained text reconstructed from the rest of its payload.
        for key in ("embedding_text_source", EMBEDDING_TEXT_KEY, EMBEDDING_TEXT_FIELD_KEY):
            ours.pop(key, None)
    return ours == theirs


async def _parents_with_fragments(
    client: Any, collection: str, ids: Sequence[int | str]
) -> set[int | str]:
    """Which of these source points have derived fragments."""
    parents: set[int | str] = set()
    for kind in (int, str):  # One condition cannot match both integers and strings.
        values = [value for value in ids if isinstance(value, kind)]
        offset = None
        while values:
            records, offset = await client.scroll(
                collection,
                limit=1000,
                offset=offset,
                scroll_filter=Filter(
                    must=[
                        _DERIVED,
                        FieldCondition(
                            key=f"{FRAGMENT_KEY}.parent_id",
                            match=MatchAny(any=cast(Any, values)),
                        ),
                    ]
                ),
                with_payload=[FRAGMENT_KEY],
                with_vectors=False,
            )
            parents.update(record.payload[FRAGMENT_KEY]["parent_id"] for record in records)
            if offset is None:
                break
    return parents


def _is_single_point(payload: dict[str, Any]) -> bool:
    try:
        marker = fragment_marker(payload)
    except ValueError:
        return False
    return marker is None or marker["count"] == 1


async def _reusable_points(client: Any, target: str, record: Any, existing: Any) -> int:
    """Size of the complete, valid fragment group a target holds for a source, or 0."""
    if _sparse_values(record.vector) != _sparse_values(existing.vector):
        return 0
    payload = existing.payload or {}
    try:
        marker = fragment_marker(payload)
        if marker is None:
            return 1
        await _verify_fragment_group(client, target, existing.id, payload, marker)
    except (EmbeddingMigrationError, ValueError):
        return 0
    return cast(int, marker["count"])


async def _copy_points(  # noqa: PLR0912, PLR0915 - source-preserving migration rejects ambiguous lineage
    storage: QdrantStorage,
    source: str,
    generation: CollectionGeneration,
    embedder: EmbeddingClient | None,
    text_resolver: TextResolver,
    *,
    allow_skip: bool,
    child_payload: ChildPayload | None = None,
    vectorize: Vectorize | None = None,
    copy_batch_points: int | None = None,
    reuse: bool = False,
    incomplete: set[int | str] | None = None,
    live: bool = False,
    compare_only: bool = False,
    on_window: Callable[[_CopyStats], Awaitable[None]] | None = None,
) -> _CopyStats:
    """Embed every source point into a generation.

    ``copy_batch_points`` sources are embedded together, by default as many as
    keep every request slot of the embedder busy. ``reuse`` keeps the target's
    copies of unchanged sources. ``incomplete`` tracks damaged groups across
    passes until their replacements succeed. ``live`` leaves out sources that
    are being replaced or have no readable text, for a later locked pass.
    ``compare_only`` fails at the first difference and never writes.
    """
    if copy_batch_points is None:
        copy_batch_points = embedder.batch_size * embedder.concurrency if embedder else 1
    if copy_batch_points < 1:
        raise ValueError("copy_batch_points must be positive")
    target = generation.physical_name
    stats = _CopyStats()
    pending: list[_PendingCopy] = []
    cleanup: list[int | str] = []
    left_out = 0

    def leave_out(record: Any, problem: str) -> None:
        """Report the first source a live pass cannot copy yet, as it may block publishing."""
        nonlocal left_out
        logger.log(
            logging.DEBUG if left_out else logging.WARNING,
            "Source %r of %s %s; publishing fails if that is still so after the build",
            record.id,
            source,
            problem,
            exc_info=logger.isEnabledFor(logging.DEBUG),
        )
        left_out += 1

    async def flush() -> None:
        if pending:
            await _copy_window(
                storage,
                source,
                target,
                embedder,
                pending,
                stats,
                generation.identity,
                child_payload=child_payload,
                vectorize=vectorize,
            )
            if incomplete:
                incomplete.difference_update(item.record.id for item in pending)
            pending.clear()
        if on_window is not None:
            await on_window(stats)

    # Dense vectors are embedded anew, so only the sparse ones are read.
    async for page in _source_pages(storage, source, with_vectors=["sparse"]):
        client = await storage.get_client()
        existing = {}
        stale: set[int | str] = set()
        if reuse and page:
            # Only a media copy is checked for a dense vector (_copy_fits_space).
            media_page = any(EMBEDDING_SOURCE_KEY in (record.payload or {}) for record in page)
            found = await client.retrieve(
                target,
                ids=[record.id for record in page],
                with_payload=True,
                with_vectors=["dense", "sparse"] if media_page else ["sparse"],
            )
            existing = {record.id: record for record in found}
            # An interrupted repair may have shrunk or removed a canonical
            # point without retiring its former children.
            stale = await _parents_with_fragments(
                client,
                target,
                [
                    record.id
                    for record in page
                    if record.id not in existing
                    or _is_single_point(existing[record.id].payload or {})
                ],
            )
        for record in page:
            payload = dict(record.payload or {})
            try:
                marker = fragment_marker(payload)
                if marker is not None:
                    await _verify_fragment_group(client, source, record.id, payload, marker)
            except (EmbeddingMigrationError, ValueError):
                if live:
                    leave_out(record, "has invalid fragment lineage")
                    continue
                raise
            try:
                media = stored_embedding_input(payload)
                text = (
                    None
                    if media is not None
                    else await _prepare_copy_payload(payload, text_resolver)
                )
            except Exception:
                if live:
                    leave_out(record, "has no recoverable text")
                    continue
                raise
            if media is None and text is None:
                if not allow_skip:
                    raise EmbeddingMigrationError(
                        f"Point {record.id!r} cannot be omitted without a source finalizer"
                    )
                continue
            sparse = record.vector.get("sparse") if isinstance(record.vector, dict) else None
            if not isinstance(sparse, (SparseVector, dict)):
                sparse = None
            # Two missing sparse vectors do not make a reusable text copy.
            if sparse is None and media is None:
                raise EmbeddingMigrationError(f"Point {record.id!r} has no retained sparse vector")
            stats.source_ids.add(record.id)
            copy = existing.get(record.id)
            if (
                copy is not None
                and (not incomplete or record.id not in incomplete)
                and _same_source(payload, copy.payload or {})
                and _copy_fits_space(copy, media, generation.identity)
            ):
                points = await _reusable_points(client, target, record, copy)
                if points and (
                    record.id not in stale
                    or (FRAGMENT_KEY in (copy.payload or {}) and not compare_only)
                ):
                    if record.id in stale:
                        # A verified singleton already covers the entire new source.
                        # Only deletion of its former children was interrupted.
                        cleanup.append(record.id)
                    stats.points += points
                    stats.reused += 1
                    continue
            if compare_only:
                raise EmbeddingMigrationError(
                    f"Point {record.id!r} of {target!r} differs from {source!r}"
                )
            if embedder is None and (media is None or _embeddable(generation.identity, media)):
                # Raised before writing anything, so a target stays untouched.
                raise _EmbedderRequiredError(
                    "Source points changed since cutover; "
                    "an embedder for the target generation is required"
                )
            replaces = copy is not None or record.id in stale
            pending.append(_PendingCopy(record, payload, text or "", sparse, replaces, media))
            # Without an embedder only dormant copies are pending; they are
            # written once the whole source is known to need no embedding.
            if embedder is not None and (
                len(pending) >= copy_batch_points
                or sum(len(item.text) for item in pending) >= _MAX_WINDOW_CHARS
            ):
                await flush()
    await flush()
    if not live:
        await _verify_fragment_orphans(await storage.get_client(), source)
    # A rollback without the required embedder must not mutate the target.
    for parent in cleanup:
        await _delete_stale_fragments(await storage.get_client(), target, parent)
    return stats


async def _delete_stale_fragments(
    client: Any, target: str, parent: int | str, keep: Sequence[PointStruct] = ()
) -> None:
    await client.delete(
        target,
        points_selector=FilterSelector(
            filter=Filter(
                must=[
                    FieldCondition(key=f"{FRAGMENT_KEY}.parent_id", match=MatchValue(value=parent)),
                    _DERIVED,
                ],
                must_not=[HasIdCondition(has_id=[point.id for point in keep])] if keep else None,
            )
        ),
        wait=True,
        ordering=WriteOrdering.STRONG,
    )


async def _copy_window(  # noqa: PLR0917
    storage: QdrantStorage,
    source: str,
    target: str,
    embedder: EmbeddingClient | None,
    window: Sequence[_PendingCopy],
    stats: _CopyStats,
    identity: EmbeddingIdentity,
    *,
    child_payload: ChildPayload | None,
    vectorize: Vectorize | None,
) -> None:
    texts_window = [item for item in window if item.media is None]
    embed_media: list[tuple[_PendingCopy, MultimodalInput]] = []
    dormant: list[_PendingCopy] = []
    for item in window:
        if item.media is not None:
            if _embeddable(identity, item.media):
                embed_media.append((item, item.media))
            else:
                dormant.append(item)
    if embedder is None and (texts_window or embed_media):
        raise _EmbedderRequiredError(
            "Source points changed since cutover; an embedder for the target generation is required"
        )
    batch: list[PointStruct] = []
    if texts_window:
        assert embedder is not None
        batch.extend(
            await _text_points(storage, source, embedder, texts_window, child_payload, vectorize)
        )
    if embed_media:
        assert embedder is not None
        vectors = await embedder.embed_multimodal_cached([media for _, media in embed_media])
        for (item, _), vector in zip(embed_media, vectors, strict=True):
            batch.append(_media_point(item, {"dense": vector}, dormant=False))
    # The target cannot embed these: keep their sources, without a dense vector,
    # so a later migration to a capable model embeds them again.
    batch.extend(_media_point(item, {}, dormant=True) for item in dormant)
    client = await storage.get_client()  # Embedding can outlast a connection.
    await _upsert_copy_points(client, target, batch)
    for item in window:
        if item.replaces:
            await _delete_stale_fragments(client, target, item.record.id, batch)
    stats.points += len(batch)
    stats.embedded += len(window) - len(dormant)
    stats.dormant += len(dormant)


def _media_point(item: _PendingCopy, vector: dict[str, Any], *, dormant: bool) -> PointStruct:
    """One unfragmented media copy; a dormant one has no dense vector."""
    payload = {
        key: value
        for key, value in item.payload.items()
        if key not in {FRAGMENT_KEY, EMBEDDING_DORMANT_KEY}
    }
    if dormant:
        payload[EMBEDDING_DORMANT_KEY] = True
    if item.sparse is not None:
        vector = {**vector, "sparse": item.sparse}
    return PointStruct(id=item.record.id, vector=vector, payload=payload)


async def _text_points(  # noqa: PLR0917
    storage: QdrantStorage,
    source: str,
    embedder: EmbeddingClient,
    window: Sequence[_PendingCopy],
    child_payload: ChildPayload | None,
    vectorize: Vectorize | None,
) -> list[PointStruct]:
    """Embed text sources, fragmenting any that exceed the model's input limit."""
    spans = [embedder.split_text(item.text, role="document") for item in window]
    texts = [span.text for group in spans for span in group]
    embedded = await embedder.embed_all(texts, role="document")
    if len(embedded) != len(texts):
        raise EmbeddingMigrationError("Embedding count does not match the copied source spans")
    client = await storage.get_client()
    vectors = iter(embedded)
    batch: list[PointStruct] = []
    for item, group in zip(window, spans, strict=True):
        assert item.sparse is not None
        points = await fragment_point(
            cast(EmbeddingClient, _WindowEmbedder(group, list(islice(vectors, len(group))))),
            point_id=item.record.id,
            payload=item.payload,
            sparse=item.sparse,
            text=item.text,
            child_payload=child_payload,
            vectorize=vectorize,
        )
        for start in range(1, len(points), 128):
            existing = await client.retrieve(
                source,
                ids=[point.id for point in points[start : start + 128]],
                with_payload=[FRAGMENT_KEY],
                with_vectors=False,
            )
            for collision in existing:
                old_marker = fragment_marker(collision.payload or {})
                if old_marker is None or old_marker["index"] == 0:
                    raise EmbeddingMigrationError(
                        f"Derived fragment ID {collision.id!r} collides with source data"
                    )
                if old_marker["parent_id"] != item.record.id:
                    raise EmbeddingMigrationError("Derived fragment IDs collide across sources")
        batch.extend(points)
    return batch


async def _delete_removed_sources(client: Any, target: str, source_ids: set[int | str]) -> int:
    """Delete the target's copies of sources, with their fragments, that no longer exist."""
    removed: set[int | str] = set()
    offset = None
    while True:
        records, offset = await client.scroll(
            target,
            limit=1000,
            offset=offset,
            with_payload=[FRAGMENT_KEY],
            with_vectors=False,
        )
        # A previous interruption may have left only children. Delete by point
        # ID so even a partial cleanup can be retried without the parent.
        stale = []
        for record in records:
            if record.id == 0 or record.id in source_ids:
                continue
            owner = _source_id(record)
            if owner not in source_ids:
                removed.add(owner)
                stale.append(record.id)
        await _delete_ids(client, target, stale)
        if offset is None:
            break
    return len(removed)


async def _verify_fragment_group(
    client: Any,
    source: str,
    point_id: int | str,
    payload: dict[str, Any],
    marker: dict[str, Any],
) -> None:
    """Authenticate a whole group against one loaded and hashed canonical source."""
    raw = stored_embedding_text(payload)
    if (
        marker["index"] != 0
        or marker["parent_id"] != point_id
        or raw is None
        or marker["source_hash"] != source_hash(raw)
        or marker["end"] > len(raw)
    ):
        raise EmbeddingMigrationError("Canonical fragment source does not match lineage")
    if marker["count"] == 1:
        # The orphan check rejects any child that claims this parent.
        if marker["end"] != len(raw):
            raise EmbeddingMigrationError("Embedding fragment group leaves source uncovered")
        return
    intervals: dict[int, tuple[int, int]] = {0: (0, marker["end"])}
    offset = None
    while True:
        children, offset = await client.scroll(
            source,
            limit=128,
            offset=offset,
            with_vectors=False,
            with_payload=[FRAGMENT_KEY, "embedding_text", "embedding_text_field", "content"],
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key=f"{FRAGMENT_KEY}.parent_id", match=MatchValue(value=point_id)
                    ),
                    FieldCondition(key=f"{FRAGMENT_KEY}.index", range=Range(gt=0)),
                ]
            ),
        )
        for child in children:
            child_payload = child.payload or {}
            child_marker = fragment_marker(child_payload)
            if child_marker is None or (
                child_marker["source_hash"] != marker["source_hash"]
                or child_marker["count"] != marker["count"]
                or child_marker["index"] in intervals
                or child_marker["end"] > len(raw)
                or stored_embedding_text(child_payload)
                != raw[child_marker["start"] : child_marker["end"]]
                or child.id
                != fragment_id(
                    point_id,
                    marker["source_hash"],
                    child_marker["start"],
                    child_marker["end"],
                    child_marker["index"],
                )
            ):
                raise EmbeddingMigrationError(
                    "Derived embedding fragment has invalid parent lineage"
                )
            intervals[child_marker["index"]] = (child_marker["start"], child_marker["end"])
        if offset is None:
            break
    if len(intervals) != marker["count"]:
        raise EmbeddingMigrationError("Embedding fragment group is incomplete")
    cursor = 0
    for index in range(marker["count"]):
        start, end = intervals[index]
        if start != cursor:
            raise EmbeddingMigrationError(
                "Embedding fragment intervals overlap or leave source uncovered"
            )
        cursor = end
    if cursor != len(raw):
        raise EmbeddingMigrationError("Embedding fragment group leaves source uncovered")


async def _fragment_faults(client: Any, source: str) -> AsyncIterator[str]:
    """Describe each derived fragment its parent does not account for, reading markers only."""
    parents: dict[int | str, dict[str, Any] | None] = {}
    offset = None
    while True:
        records, offset = await client.scroll(
            source,
            limit=128,
            offset=offset,
            with_vectors=False,
            with_payload=[FRAGMENT_KEY],
            scroll_filter=Filter(must=[_DERIVED]),
        )
        markers = [_marker_or_none(record) for record in records]
        wanted = dict.fromkeys(marker["parent_id"] for marker in markers if marker)
        if missing := [parent_id for parent_id in wanted if parent_id not in parents]:
            found = await client.retrieve(
                source, ids=missing, with_vectors=False, with_payload=[FRAGMENT_KEY]
            )
            parents.update((record.id, _marker_or_none(record)) for record in found)
        for marker in markers:
            if marker is None:
                yield "Malformed derived embedding fragment"
                continue
            parent = parents.get(marker["parent_id"])
            if parent is None or parent["index"] != 0 or parent["parent_id"] != marker["parent_id"]:
                yield "Orphaned derived embedding fragment"
            elif (marker["source_hash"], marker["count"]) != (
                parent["source_hash"],
                parent["count"],
            ):
                yield "Derived embedding fragment has invalid parent lineage"
        if offset is None:
            return
        parents = {parent_id: parents.get(parent_id) for parent_id in wanted}


def _marker_or_none(record: Any) -> dict[str, Any] | None:
    try:
        return fragment_marker(record.payload or {})
    except ValueError:
        return None


def _source_id(record: Any) -> int | str:
    """Only a valid derived marker can claim another point as its owner."""
    marker = _marker_or_none(record)
    owner = marker["parent_id"] if marker and marker["index"] > 0 else record.id
    return cast(int | str, owner)


async def _verify_fragment_orphans(client: Any, source: str) -> None:
    async for fault in _fragment_faults(client, source):
        raise EmbeddingMigrationError(fault)


async def _verify_candidate_fragments(client: Any, generation: CollectionGeneration) -> None:
    """A finalizer may replace groups, but every retained group must be complete."""
    target = generation.physical_name
    offset = None
    while True:
        records, offset = await client.scroll(
            target,
            limit=_PAGE_SOURCES,
            offset=offset,
            scroll_filter=Filter(must_not=[_DERIVED, HasIdCondition(has_id=[0])]),
            with_payload=True,
            with_vectors=False,
        )
        for record in records:
            payload = record.payload or {}
            marker = fragment_marker(payload)
            if marker is not None:
                await _verify_fragment_group(
                    client, target, cast(int | str, record.id), payload, marker
                )
            elif EMBEDDING_SOURCE_KEY in payload:
                media = stored_embedding_input(payload)
                if (
                    media is not None
                    and payload.get(EMBEDDING_DORMANT_KEY)
                    and _embeddable(generation.identity, media)
                ):
                    raise EmbeddingMigrationError("Finalizer left embeddable media dormant")
        if offset is None:
            await _verify_fragment_orphans(client, target)
            return


async def _prepare_copy_payload(payload: dict[str, Any], text_resolver: TextResolver) -> str | None:
    text = stored_embedding_text(payload)
    if text is not None:
        return text
    text = await text_resolver(payload)
    if text is None:
        return None
    if not isinstance(text, str) or not text:
        raise EmbeddingMigrationError("Source point has no usable embedding text")
    payload["embedding_text_source"] = (
        "legacy-note-metadata" if payload.get("type") == "note" else "legacy-reconstruction"
    )
    # Preserve exact source input once. A retained document chunk can be larger
    # than the embedding context; duplicating it can exceed the request limit.
    if payload.get("content") == text:
        payload[EMBEDDING_TEXT_FIELD_KEY] = "content"
    else:
        payload[EMBEDDING_TEXT_KEY] = text
    return text


async def _upsert_copy_points(client: Any, collection: str, points: list[PointStruct]) -> None:
    """Bound actual UTF-8 REST bodies, retaining server-confirmed write ordering."""
    envelope_bytes = len(
        PointsList(points=[])
        .model_dump_json(
            by_alias=True,
            exclude_none=True,
            exclude_unset=True,
        )
        .encode()
    )
    batch: list[PointStruct] = []
    batch_bytes = envelope_bytes
    for point in points:
        # Match qdrant-client's REST serializer, including escaping, omitted
        # fields, Unicode and float representation; payload character counts
        # and fixed point-count batches cannot bound request size.
        point_bytes = len(
            point.model_dump_json(
                by_alias=True,
                exclude_none=True,
                exclude_unset=True,
            ).encode()
        )
        if point_bytes + envelope_bytes > _MAX_UPSERT_BYTES:
            raise EmbeddingMigrationError(
                f"Point {point.id!r} needs {point_bytes + envelope_bytes} serialized bytes, "
                f"exceeding the {_MAX_UPSERT_BYTES}-byte migration request budget"
            )
        if batch and batch_bytes + 1 + point_bytes > _MAX_UPSERT_BYTES:
            await client.upsert(collection, batch, wait=True, ordering=WriteOrdering.STRONG)
            batch = []
            batch_bytes = envelope_bytes
        batch_bytes += point_bytes + bool(batch)
        batch.append(point)
    if batch:
        await client.upsert(collection, batch, wait=True, ordering=WriteOrdering.STRONG)


def _exception_description(error: Exception) -> str:
    """Retain wrapped transport types when their ordinary message is empty."""
    descriptions = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        descriptions.append(f"{type(current).__name__}: {current!s}".rstrip(": "))
        cause = current.__cause__ or current.__context__
        if cause is None and isinstance(current, ResponseHandlingException):
            cause = current.source
        current = cause
    return " caused by ".join(descriptions)


async def _publish(
    storage: QdrantStorage, logical_name: str, physical_name: str, *, already_published: bool
) -> None:
    client = await storage.get_client()
    aliases = await client.get_aliases()
    alias_name = _alias_name(logical_name)
    operations: list[CreateAliasOperation | DeleteAliasOperation] = []
    first = not any(alias.alias_name == alias_name for alias in aliases.aliases)
    if not first:
        operations.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias_name)))
    operations.append(
        CreateAliasOperation(
            create_alias=CreateAlias(
                collection_name=physical_name,
                alias_name=alias_name,
            )
        )
    )

    async def commit() -> None:
        # Retire a legacy collection before sending the swap. A lost response or
        # a crash after the swap must not leave a first publication unrecorded.
        # Until the alias is confirmed, readers take the generation itself.
        may_have_committed = False
        try:
            if not already_published:
                await _update_manifest(
                    storage, physical_name, published=True, alias_pending=first
                )
            may_have_committed = True
            if not await client.update_collection_aliases(change_aliases_operations=operations):
                may_have_committed = False
                raise EmbeddingMigrationError(f"Qdrant rejected alias change for {alias_name!r}")
        except Exception as error:
            # Only undo a new fence for an unsent or explicitly rejected swap.
            # An absent alias after a timeout does not prove the request failed.
            rejected = (
                isinstance(error, UnexpectedResponse)
                and error.status_code in (400, 401, 403, 404, 409, 422)
            )
            if not already_published and (not may_have_committed or rejected):
                await _update_manifest(
                    storage, physical_name, published=False, alias_pending=False
                )
            raise

        if first or already_published:
            try:
                # From here on, a missing alias is a fault.
                await _update_manifest(storage, physical_name, alias_pending=False)
            except Exception:
                # The next writer or migration does it.
                logger.warning("Could not confirm the alias of %s", physical_name, exc_info=True)

    # Cancellation must not release the writer lock before the outcome settles.
    if await _settle(asyncio.create_task(commit())):
        raise asyncio.CancelledError


async def _finish_first_publication(
    storage: QdrantStorage, logical_name: str, text_resolver: TextResolver
) -> None:
    """Restore the alias of a first publication that stopped before creating it.

    Earlier versions left the same manifest behind whether the alias was never
    created or was lost later. Only a generation that still equals the legacy
    collection it was built from is published; otherwise the alias stays missing.
    """
    async with embedding_collection_lock(storage, logical_name):
        try:
            await active_embedding_collection(storage, logical_name)
            return
        except _MissingAliasError as error:
            missing = error
        published = [
            (name, manifest)
            for name in await storage.list_collections(prefix="vcgen_")
            if (raw := _raw_manifest(metadata := await storage.get_metadata(name)))
            and raw.get("logical_name") == logical_name
            and raw.get("state") == "ready"
            and raw.get("published", raw.get("schema") in (None, 1))
            and (manifest := _parse_manifest(metadata))
        ]
        if (
            len(published) != 1
            or published[0][1].previous_collection != logical_name
            or not await storage.collection_exists(logical_name)
        ):
            raise missing
        target, manifest = published[0]
        generation = CollectionGeneration(logical_name, target, manifest.identity, True)
        await _verify_generation(storage, generation)
        try:
            stats = await _copy_points(
                storage,
                logical_name,
                generation,
                None,
                text_resolver,
                allow_skip=False,
                reuse=True,
                incomplete=await _incomplete_groups(storage, target),
                compare_only=True,
            )
        except EmbeddingMigrationError as error:
            raise missing from error
        client = await storage.get_client()
        if (await client.count(target, exact=True)).count != stats.points + 1:
            raise missing
        logger.warning("Restoring the missing alias of %s to %s", logical_name, target)
        await _publish(storage, logical_name, target, already_published=True)


async def _migration_source(
    storage: QdrantStorage, logical_name: str, text_resolver: TextResolver
) -> str | None:
    """The active collection, once an interrupted first publication is finished."""
    try:
        source = await active_embedding_collection(storage, logical_name)
    except _MissingAliasError:
        await _finish_first_publication(storage, logical_name, text_resolver)
        source = await active_embedding_collection(storage, logical_name)
    active = _parse_manifest(await storage.get_metadata(source)) if source else None
    if active is None or not active.alias_pending:
        return source
    async with embedding_collection_lock(storage, logical_name):
        # Whoever held the lock may have finished it, or even replaced the generation.
        source = await active_embedding_collection(storage, logical_name)
        active = _parse_manifest(await storage.get_metadata(source)) if source else None
        if source and active is not None and active.alias_pending:
            await _publish(storage, logical_name, source, already_published=True)
    return source


async def _copy_indexes(
    storage: QdrantStorage,
    source: str | None,
    target: str,
    payload_indexes: Sequence[tuple[str, PayloadIndexSchema]],
) -> None:
    indexes: dict[str, Any] = {}
    client = await storage.get_client()
    if source:
        info = await client.get_collection(source)
        for key, schema in info.payload_schema.items():
            indexes[key] = schema.params or schema.data_type
    # Declared indexes win over the source's schema for the same field, so a
    # changed declaration is not built from stale parameters and then rebuilt
    # on the next bind. Indexes only the source has are carried over as-is.
    indexes.update(payload_indexes)
    await storage.ensure_payload_indexes(target, list(indexes.items()))


async def current_embedding_binding(
    storage: QdrantStorage, logical_name: str, embedder: EmbeddingClient
) -> CollectionGeneration | None:
    """Return this client's binding if it is still current, without the collection lock.

    Returns the generation an earlier ensure_embedding_collection() call bound
    for this client, logical name and storage scope only when the client's
    identity is already resolved, unchanged and equal to the binding's, the
    active alias still names the bound physical collection, and that collection
    still has the bound dense schema and ready manifest. Otherwise it returns
    None, and only the locked ensure_embedding_collection() path can bind,
    rebind, migrate or fail closed. This check never probes identity, embeds,
    creates, migrates, publishes, writes manifests or creates payload indexes.
    It does not inspect payload indexes either, so ensure_embedding_collection()
    uses it only for calls that request none. Qdrant read errors propagate.

    Every call re-verifies the generation instead of trusting the alias. The
    alias shows which collection name is active, not what that collection now
    holds: a collection discovered under its logical name (an untouched legacy
    collection, which has no alias) can be deleted and recreated under the same
    name, and a writer outside this protocol can delete or overwrite the
    manifest in point ID 0, which store_metadata() fences only on generation
    collections. The locked path raises in both cases. Re-verifying keeps this
    check a subset of the locked path's checks, so it returns only what that
    path would, for one collection lookup and one point read and no lock.

    A replacement published after this check leaves the caller on the previous
    generation until its operation ends. That generation stays readable:
    _publish() only moves the alias, in one atomic request, and only
    prune_embedding_generations() deletes collections. The client's next
    check then returns None, and the locked path fails closed (or rebinds when
    the new generation has the same document space) as it does today; a read that
    bound under the lock just before the publish has the same window. Deleting
    generations is left to operators: one deleted within that window fails the
    caller's next request with Qdrant's not-found error, as it would for a read
    bound under the lock.
    """
    bound = _bindings.get(embedder, {}).get((_storage_scope(storage.url), logical_name))
    if bound is None or embedder.resolved_identity() != bound.identity:
        return None
    if await active_embedding_collection(storage, logical_name) != bound.physical_name:
        return None
    try:
        await _verify_generation(storage, bound)
    except EmbeddingMigrationError:
        return None
    return bound


async def _create_candidate(
    storage: QdrantStorage,
    logical_name: str,
    source: str | None,
    identity: EmbeddingIdentity,
    metadata: dict[str, Any] | None,
    **fields: Any,
) -> CollectionGeneration:
    target = f"{_candidate_prefix(logical_name, source, identity)}{uuid4().hex}"
    generation = CollectionGeneration(logical_name, target, identity, source is not None)
    await storage.create_collection(target, dense_dim=identity.dimension)
    await _write_manifest(storage, generation, source, metadata or {}, "building", **fields)
    client = await storage.get_client()
    await client.create_payload_index(
        collection_name=target,
        field_name=f"{FRAGMENT_KEY}.parent_id",
        field_schema=PayloadSchemaType.KEYWORD,
        wait=True,
    )
    return generation


def _candidate_prefix(logical_name: str, source: str | None, identity: EmbeddingIdentity) -> str:
    lineage = hashlib.sha256(
        f"{logical_name}\0{source}\0{identity.document_fingerprint}".encode()
    ).hexdigest()
    return f"vcgen_{lineage[:24]}_"


async def _finish_cutover(
    storage: QdrantStorage,
    generation: CollectionGeneration,
    *,
    source: str | None,
    index_source: str | None,
    copied: int,
    cutover: dict[str, Any],
    finalize_candidate: CandidateFinalizer | None,
    payload_indexes: Sequence[tuple[str, PayloadIndexSchema]],
    metadata: dict[str, Any] | None = None,
) -> None:
    """Verify a copied target, mark it ready and publish it, under the collection lock."""
    client = await storage.get_client()
    target = generation.physical_name
    # Check every generated point even when a finalizer will add source-backed
    # groups. A finalizer must never mask an incomplete transport write.
    count = await client.count(target, exact=True)
    if count.count != copied + 1:
        raise EmbeddingMigrationError("Candidate point count does not match the completed copy")
    if finalize_candidate is not None:
        await finalize_candidate(target)
        await _verify_candidate_fragments(client, generation)
        if await _incomplete_groups(storage, target):
            raise EmbeddingMigrationError("Finalized candidate has missing vectors")
    await _copy_indexes(storage, index_source, target, payload_indexes)
    if metadata is None:
        metadata = await storage.get_metadata(target)
    await _write_manifest(storage, generation, source, metadata or {}, "ready", **cutover)
    await _verify_generation(storage, generation)
    await _publish(
        storage, generation.logical_name, target, already_published=cutover.get("published", False)
    )


def _incomplete(source: str | None, target: str, error: Exception) -> EmbeddingMigrationError:
    return EmbeddingMigrationError(
        f"Embedding migration did not complete; source {source!r} is retained and "
        f"candidate {target!r} requires an active-pointer check before reuse: "
        f"{_exception_description(error)}"
    )


async def _check_inline_migration(
    storage: QdrantStorage,
    logical_name: str,
    source: str,
    policy: AutoMigrate,
    max_points: int,
) -> None:
    advice = (
        f"run `vector-core-embed migrate` for {logical_name!r}, "
        "or restore the previous embedding configuration"
    )
    if policy == "never":
        raise EmbeddingMigrationError(
            f"Collection {source!r} needs re-embedding and automatic migration is off; {advice}"
        )
    if policy == "auto":
        count = await _count_sources(await storage.get_client(), source)
        if count > max_points:
            raise EmbeddingMigrationError(
                f"Collection {source!r} needs {count} points re-embedded, more than the "
                f"inline limit of {max_points}; {advice}"
            )


async def _expected_identity(embedder: EmbeddingClient) -> EmbeddingIdentity:
    """The identity to look for, without a probe if the dimension is configured.

    Binding a ready generation confirms that dimension from its schema and
    manifest, and the client checks every response against it.
    """
    if embedder.dim > 0:
        return embedder.configured_identity()
    return await embedder.resolve_identity()


async def ensure_embedding_collection(  # noqa: PLR0912, PLR0915 - one fail-closed binding decision
    storage: QdrantStorage,
    logical_name: str,
    embedder: EmbeddingClient,
    text_resolver: TextResolver,
    *,
    payload_indexes: Sequence[tuple[str, PayloadIndexSchema]] = (),
    lock_held: bool = False,
    finalize_candidate: CandidateFinalizer | None = None,
    child_payload: ChildPayload | None = None,
    vectorize: Vectorize | None = None,
    auto_migrate: AutoMigrate | None = None,
    inline_migration_max_points: int | None = None,
    allow_rollback: bool = False,
) -> CollectionGeneration:
    """Bind to a complete compatible generation, rebuilding reversibly if needed.

    Unknown legacy identity always needs re-embedding. All point types are
    copied; a resolver must fail rather than fabricate unavailable source text.
    Returning None omits a point for an optional source-backed finalizer, which
    must raise on any incomplete rebuild. Failed candidates are retained and
    never published. Retrying starts a fresh candidate, so deletes during an
    interrupted build cannot strand stale points.

    ``auto_migrate`` and ``inline_migration_max_points`` default to the
    client's, then to the global settings, and decide whether an existing index
    may be rebuilt here at all.
    Returning to an embedding space this index has already left is refused
    unless ``allow_rollback`` is set, so a client with an outdated configuration
    cannot undo a migration.

    A client already bound before another client publishes a replacement fails
    closed on its next operation. Construct a new client for an intentional
    configuration change. The discovery alias is never a vector I/O target.

    A configured dimension is verified by the ready generation it binds to. Only
    an automatic one, or building a generation, takes a request to the backend.

    With lock_held=False and no payload_indexes, a client whose binding
    current_embedding_binding() confirms, or an unbound client whose embedding
    space the active generation already holds, is bound without taking the
    collection lock, so its reads never wait for a write or migration that
    holds it. Every other call takes the lock; a payload index request is
    ensured under it on every call, as Qdrant's index state is not part of the
    lock-free check.
    """
    binding_key = (_storage_scope(storage.url), logical_name)
    bindings = _bindings.setdefault(embedder, {})
    if not lock_held:
        # Index state is not part of the lock-free check, so index requests lock.
        if not payload_indexes:
            if reused := await current_embedding_binding(storage, logical_name, embedder):
                return reused
            if binding_key not in bindings:
                identity = await _expected_identity(embedder)
                source = await active_embedding_collection(storage, logical_name)
                if source is not None:
                    generation = CollectionGeneration(logical_name, source, identity, False)
                    try:
                        verified = await _verify_generation(storage, generation)
                    except EmbeddingMigrationError:
                        logger.debug("No compatible generation to bind", exc_info=True)
                    else:
                        if not _capabilities_need_upgrade(verified.identity, identity):
                            embedder.adopt_identity(identity)
                            bindings[binding_key] = generation
                            return generation
        async with embedding_collection_lock(storage, logical_name):
            return await ensure_embedding_collection(
                storage,
                logical_name,
                embedder,
                text_resolver,
                payload_indexes=payload_indexes,
                lock_held=True,
                finalize_candidate=finalize_candidate,
                child_payload=child_payload,
                vectorize=vectorize,
                auto_migrate=auto_migrate,
                inline_migration_max_points=inline_migration_max_points,
                allow_rollback=allow_rollback,
            )

    identity = await _expected_identity(embedder)
    source = await active_embedding_collection(storage, logical_name)
    bound = bindings.get(binding_key)
    if bound is not None:
        if source != bound.physical_name and source:
            current = _parse_manifest(await storage.get_metadata(source))
            if _is_ready(current, identity):
                bound = CollectionGeneration(logical_name, source, identity, False)
        if source != bound.physical_name or identity != bound.identity:
            raise EmbeddingMigrationError(
                "Embedding collection was superseded; restart the client before further operations"
            )
        verified = await _verify_generation(storage, bound)
        if verified.alias_pending:
            await _publish(storage, logical_name, bound.physical_name, already_published=True)
        if payload_indexes:
            await storage.ensure_payload_indexes(bound.physical_name, list(payload_indexes))
        bindings[binding_key] = bound
        return bound

    metadata = await storage.get_metadata(source) if source else None
    active = _parse_manifest(metadata)
    if source and active is not None and active.alias_pending:
        await _publish(storage, logical_name, source, already_published=True)
    if source and _is_ready(active, identity):
        generation = CollectionGeneration(logical_name, source, identity, False)
        verified = await _verify_generation(storage, generation)
        embedder.adopt_identity(identity)
        await _persist_upgraded_capabilities(storage, source, verified, identity)
        if payload_indexes:
            await storage.ensure_payload_indexes(source, list(payload_indexes))
        bindings[binding_key] = generation
        return generation

    # Only the backend can confirm the dimension of a generation still to be built.
    identity = await embedder.resolve_identity()
    if active is not None and not allow_rollback:
        if identity.document_fingerprint in active.superseded:
            raise EmbeddingMigrationError(
                f"Refusing to migrate {logical_name!r} back to superseded embedding model "
                f"{identity.model!r}; it now uses {active.identity.model!r}. Update this client's "
                "embedding configuration, or roll back explicitly."
            )
    if source:
        await _check_inline_migration(
            storage,
            logical_name,
            source,
            auto_migrate or embedder.auto_migrate or settings.embedding_auto_migrate,
            next(
                limit
                for limit in (
                    inline_migration_max_points,
                    embedder.inline_migration_max_points,
                    settings.embedding_inline_migration_max_points,
                )
                if limit is not None
            ),
        )

    # Never reuse a previously built target: A -> B -> A must start from B, and
    # an interrupted build's source may have changed before a retry.
    generation = await _create_candidate(storage, logical_name, source, identity, metadata)
    try:
        stats = _CopyStats()
        if source:
            stats = await _copy_points(
                storage,
                source,
                generation,
                embedder,
                text_resolver,
                allow_skip=finalize_candidate is not None,
                child_payload=child_payload,
                vectorize=vectorize,
            )
        await _finish_cutover(
            storage,
            generation,
            source=source,
            index_source=source,
            copied=stats.points,
            cutover=_cutover_fields(source, active, identity),
            finalize_candidate=finalize_candidate,
            payload_indexes=payload_indexes,
        )
    except Exception as error:
        raise _incomplete(source, generation.physical_name, error) from error
    bindings[binding_key] = generation
    return generation


async def _find_candidate(
    storage: QdrantStorage,
    logical_name: str,
    source: str | None,
    active: _Manifest | None,
    identity: EmbeddingIdentity,
) -> tuple[str, _Manifest] | None:
    """Find the most complete build of this exact migration.

    A finished build that was never published counts too, whichever version or
    procedure made it: a process died, or is still at work, just before the alias
    change. Its epoch is above that of the active generation.
    """
    best: tuple[str, _Manifest] | None = None
    prefix = _candidate_prefix(logical_name, source, identity)
    for name in await storage.list_collections(prefix=prefix):
        metadata = await storage.get_metadata(name)
        manifest = _parse_manifest(metadata)
        if manifest is None:
            continue
        if manifest.state == "building":
            # Inline builds are not resumed: their builder does not hold the build lock.
            usable = bool((_raw_manifest(metadata) or {}).get("resumable"))
        else:
            usable = _is_unpublished(manifest.state, manifest.epoch, active.epoch if active else 0)
        if (
            usable
            and manifest.logical_name == logical_name
            and manifest.source == source
            and manifest.identity.matches_document_space(identity)
            and (best is None or manifest.copied_sources > best[1].copied_sources)
        ):
            best = (name, manifest)
    return best


def _is_unpublished(state: str | None, epoch: int, active_epoch: int) -> bool:
    """Whether a finished generation was never active; a cutover raises the epoch."""
    return state == "ready" and epoch > active_epoch


async def _claim_candidate(
    storage: QdrantStorage,
    logical_name: str,
    source: str,
    active: _Manifest | None,
    identity: EmbeddingIdentity,
) -> tuple[str, _Manifest] | None:
    """Find a build to continue, for a caller that holds the build lock.

    A finished, unpublished one becomes a staged build again. Its builder may be
    about to publish it under the collection lock, without the build lock; once
    the collection lock is free, that builder is done or dead.
    """
    found = await _find_candidate(storage, logical_name, source, active, identity)
    if found is None or found[1].state == "building":
        return found
    async with embedding_collection_lock(storage, logical_name):
        if await active_embedding_collection(storage, logical_name) != source:
            raise EmbeddingMigrationError(
                f"Collection {source!r} was superseded before the build; start again"
            )
        active = _parse_manifest(await storage.get_metadata(source))
        found = await _find_candidate(storage, logical_name, source, active, identity)
        if found and found[1].state == "ready":
            await _update_manifest(storage, found[0], state="building", resumable=True)
        return found


async def _survey_sources(
    storage: QdrantStorage,
    source: str,
    identity: EmbeddingIdentity,
    text_resolver: TextResolver,
    counts: Counter[str],
) -> None:
    """Count what a migration would embed, and what would stop it from publishing."""
    async for page in _source_pages(storage, source, with_vectors=["sparse"]):
        client = await storage.get_client()
        for record in page:
            counts["total_sources"] += 1
            payload = dict(record.payload or {})
            try:
                marker = fragment_marker(payload)
                if marker is not None:
                    await _verify_fragment_group(client, source, record.id, payload, marker)
            except (EmbeddingMigrationError, ValueError):
                _plan_logger.debug("Source %r has invalid lineage", record.id, exc_info=True)
                counts["invalid_lineage_sources"] += 1
            try:
                item = stored_embedding_input(payload)
                text = None if item else await _prepare_copy_payload(payload, text_resolver)
            except Exception:
                _plan_logger.debug("Source %r has no text", record.id, exc_info=True)
                item = text = None
            if item is not None:
                counts["media_sources"] += 1
                counts["dormant_media_sources"] += not _embeddable(identity, item)
            elif text is None:
                counts["missing_sources"] += 1
            else:
                counts["total_chars"] += len(text)
                counts["missing_sparse_sources"] += sparse_indices(record) is None
    async for _ in _fragment_faults(await storage.get_client(), source):
        counts["orphaned_fragments"] += 1


async def plan_embedding_migration(
    storage: QdrantStorage,
    logical_name: str,
    embedder: EmbeddingClient,
    text_resolver: TextResolver | None = None,
    *,
    preflight_check: bool = True,
) -> MigrationPlan:
    """Inspect a migration without writing anything.

    ``preflight_check`` also asks the backend about its models and validates
    the embedding dimension; without it the dimension must be configured.
    Problems that would make publishing fail are logged as warnings.
    """
    resolve = text_resolver or resolve_shared_embedding_text
    model_info = None
    if preflight_check:
        identity = await embedder.resolve_identity()
        try:
            model_info = await embedder.discover_model_info()
        except Exception:
            logger.debug("Embedding model discovery failed", exc_info=True)
    else:
        identity = embedder.configured_identity()
    source = await active_embedding_collection(storage, logical_name)
    active = _parse_manifest(await storage.get_metadata(source)) if source else None
    needs_migration = not _is_ready(active, identity) or (
        source is not None
        and await _has_revivable_media(await storage.get_client(), source, identity)
    )
    counts = Counter(total_sources=0, total_chars=0, missing_sources=0)
    if source and needs_migration:
        await _survey_sources(storage, source, identity, resolve, counts)
    elif source:
        counts["total_sources"] = await _count_sources(await storage.get_client(), source)
    candidate = (
        await _find_candidate(storage, logical_name, source, active, identity)
        if needs_migration
        else None
    )
    plan = MigrationPlan(
        logical_name=logical_name,
        source_collection=source,
        source_identity=active.identity if active else None,
        target_identity=identity,
        needs_migration=needs_migration,
        resumable_collection=candidate[0] if candidate else None,
        resumable_sources=candidate[1].copied_sources if candidate else 0,
        reverts_superseded=needs_migration
        and active is not None
        and identity.document_fingerprint in active.superseded,
        model_info=model_info,
        **counts,
    )
    for blocker in plan.blockers:
        _plan_logger.warning("Migrating %s: %s", logical_name, blocker)
    return plan


@asynccontextmanager
async def _build_lock(storage: QdrantStorage, logical_name: str) -> AsyncIterator[None]:
    """Reject a second staged build; a candidate must have one writer."""
    async with AsyncExitStack() as stack:
        try:
            await stack.enter_async_context(
                async_file_lock(
                    f"{_lock_scope(storage, logical_name)}-build", timeout=0, lock_dir=_lock_dir()
                )
            )
        except TimeoutError as error:
            raise EmbeddingMigrationError(
                f"Another embedding migration of {logical_name!r} is running"
            ) from error
        yield


async def run_embedding_migration(  # noqa: PLR0915 - one build, catch-up and cutover
    storage: QdrantStorage,
    logical_name: str,
    embedder: EmbeddingClient,
    text_resolver: TextResolver | None = None,
    *,
    finalize_candidate: CandidateFinalizer | None = None,
    child_payload: ChildPayload | None = None,
    vectorize: Vectorize | None = None,
    payload_indexes: Sequence[tuple[str, PayloadIndexSchema]] | None = None,
    resume: bool = True,
    build_only: bool = False,
    copy_batch_points: int | None = None,
    progress_callback: ProgressCallback | None = None,
) -> MigrationResult:
    """Migrate in two stages, so writers wait only for the second.

    The build copies the active collection into a candidate without the
    collection lock. An interrupted build keeps its candidate, and ``resume``
    continues it. The catch-up embeds what changed during the build, still
    without the lock, then takes it to reconcile the last changes and publish.
    ``build_only`` stops before the catch-up; a later call publishes.
    ``copy_batch_points`` is the number of sources embedded together, by default
    the embedder's batch size times its concurrency.

    This is an explicit request, so neither the inline migration policy nor
    the guard against superseded embedding spaces applies.
    """
    resolve = text_resolver or resolve_shared_embedding_text
    async with _build_lock(storage, logical_name):
        identity = await embedder.resolve_identity()
        source = await _migration_source(storage, logical_name, resolve)
        if source is None:
            raise EmbeddingMigrationError(f"No active collection found for {logical_name!r}")
        metadata = await storage.get_metadata(source)
        active = _parse_manifest(metadata)
        client = await storage.get_client()
        # The same document space can still gain a modality its dormant sources need.
        if (
            active is not None
            and _is_ready(active, identity)
            and not await _has_revivable_media(client, source, identity)
        ):
            if _capabilities_need_upgrade(active.identity, identity):
                async with embedding_collection_lock(storage, logical_name):
                    refreshed = _parse_manifest(await storage.get_metadata(source))
                    if refreshed is not None and _is_ready(refreshed, identity):
                        await _persist_upgraded_capabilities(storage, source, refreshed, identity)
            return MigrationResult(
                logical_name, source, source, identity, "unchanged", active.epoch
            )
        found = (
            await _claim_candidate(storage, logical_name, source, active, identity)
            if resume
            else None
        )
        total = await _count_sources(client, source)
        if found:
            generation = CollectionGeneration(logical_name, found[0], identity, True)
        else:
            generation = await _create_candidate(
                storage,
                logical_name,
                source,
                identity,
                metadata,
                resumable=True,
                copied_sources=0,
                total_sources=total,
            )
        target = generation.physical_name
        incomplete = await _incomplete_groups(storage, target) if found else set()

        async def copy(
            stage: Literal["build", "catch_up"], *, reuse: bool = True, live: bool = True
        ) -> _CopyStats:
            async def progress(stats: _CopyStats) -> None:
                done = stats.embedded + stats.reused + stats.dormant
                size = max(total, done)
                if stage == "build":
                    await _update_manifest(storage, target, copied_sources=done, total_sources=size)
                if progress_callback is not None:
                    progress_callback(MigrationProgress(logical_name, target, stage, done, size))

            return await _copy_points(
                storage,
                source,
                generation,
                embedder,
                resolve,
                allow_skip=finalize_candidate is not None,
                child_payload=child_payload,
                vectorize=vectorize,
                copy_batch_points=copy_batch_points,
                reuse=reuse,
                incomplete=incomplete,
                live=live,
                on_window=progress,
            )

        try:
            async for fault in _fragment_faults(client, source):
                logger.warning(
                    "%s in %s; publishing fails if that is still so after the build", fault, source
                )
                break
            built = await copy("build", reuse=found is not None)
            if build_only:
                return MigrationResult(
                    logical_name,
                    source,
                    target,
                    identity,
                    "built",
                    active.epoch if active else 0,
                    embedded_sources=built.embedded,
                    reused_sources=built.reused,
                    dormant_sources=built.dormant,
                )
            # Writers wait for everything under the lock, so leave little to do there.
            for _ in range(_MAX_CATCH_UP_PASSES):
                changed = await copy("catch_up")
                built.embedded += changed.embedded
                built.dormant += changed.dormant
                if not changed.embedded:
                    break
            await _copy_indexes(storage, source, target, payload_indexes or ())
            async with embedding_collection_lock(storage, logical_name):
                if await active_embedding_collection(storage, logical_name) != source:
                    raise EmbeddingMigrationError(
                        f"Collection {source!r} was superseded during the build"
                    )
                caught_up = await copy("catch_up", live=False)
                client = await storage.get_client()
                deleted = await _delete_removed_sources(client, target, caught_up.source_ids)
                metadata = await storage.get_metadata(source)
                active = _parse_manifest(metadata)
                done = len(caught_up.source_ids)
                cutover = {
                    **_cutover_fields(source, active, identity),
                    "copied_sources": done,
                    "total_sources": done,
                }
                # Writers may have updated the source's metadata since the build began.
                await _write_manifest(
                    storage,
                    generation,
                    source,
                    metadata or {},
                    "building",
                    resumable=True,
                    copied_sources=done,
                    total_sources=done,
                )
                await _finish_cutover(
                    storage,
                    generation,
                    source=source,
                    index_source=source,
                    copied=caught_up.points,
                    cutover=cutover,
                    finalize_candidate=finalize_candidate,
                    payload_indexes=payload_indexes or (),
                )
        except Exception as error:
            raise _incomplete(source, target, error) from error
    return MigrationResult(
        logical_name,
        source,
        target,
        identity,
        "published",
        cutover["epoch"],
        embedded_sources=built.embedded + caught_up.embedded,
        reused_sources=built.reused,
        deleted_sources=deleted,
        dormant_sources=built.dormant + caught_up.dormant,
    )


async def rollback_embedding_migration(
    storage: QdrantStorage,
    logical_name: str,
    *,
    target_collection: str | None = None,
    embedder: EmbeddingClient | None = None,
    text_resolver: TextResolver | None = None,
    child_payload: ChildPayload | None = None,
    vectorize: Vectorize | None = None,
    payload_indexes: Sequence[tuple[str, PayloadIndexSchema]] | None = None,
) -> MigrationResult:
    """Publish a retained generation again, by default the one the active one replaced.

    Deletes since cutover need no embedding. Points added or changed since
    then do, with an ``embedder`` of the target's embedding space.
    """
    async with embedding_collection_lock(storage, logical_name):
        source = await active_embedding_collection(storage, logical_name)
        metadata = await storage.get_metadata(source) if source else None
        active = _parse_manifest(metadata)
        if source is None or active is None:
            raise EmbeddingMigrationError(f"{logical_name!r} has no generation to roll back from")
        target = target_collection or active.previous_collection
        if active.alias_pending:
            await _publish(storage, logical_name, source, already_published=True)
        if target is None:
            raise EmbeddingMigrationError(f"{logical_name!r} has no previous generation")
        if target == source:
            raise EmbeddingMigrationError(f"Generation {target!r} is already active")
        if not await storage.collection_exists(target):
            raise EmbeddingMigrationError(f"Rollback target {target!r} no longer exists")
        manifest = _parse_manifest(await storage.get_metadata(target))
        if manifest is None or manifest.state != "ready" or manifest.logical_name != logical_name:
            raise EmbeddingMigrationError(
                f"Rollback target {target!r} is not a ready generation of {logical_name!r}"
            )
        generation = CollectionGeneration(logical_name, target, manifest.identity, True)
        await _verify_generation(storage, generation)
        incomplete = await _incomplete_groups(storage, target)

        async def copy(client: EmbeddingClient | None) -> _CopyStats:
            return await _copy_points(
                storage,
                source,
                generation,
                client,
                text_resolver or resolve_shared_embedding_text,
                allow_skip=False,
                child_payload=child_payload,
                vectorize=vectorize,
                reuse=True,
                incomplete=incomplete,
            )

        try:
            # Without an embedder this writes nothing before finding a point that needs one.
            try:
                stats = await copy(None)
            except _EmbedderRequiredError:
                if embedder is None:
                    raise
                if not manifest.identity.matches_document_space(await embedder.resolve_identity()):
                    raise EmbeddingMigrationError(
                        f"The embedder does not match rollback target {target!r}, "
                        f"which uses {manifest.identity.model!r}"
                    ) from None
                stats = await copy(embedder)
            client = await storage.get_client()
            deleted = await _delete_removed_sources(client, target, stats.source_ids)
            cutover = _cutover_fields(source, active, manifest.identity)
            await _finish_cutover(
                storage,
                generation,
                source=manifest.source,
                index_source=source,
                copied=stats.points,
                cutover={**cutover, "published": True},
                finalize_candidate=None,
                payload_indexes=payload_indexes or (),
                # The active metadata describes the points just reconciled.
                metadata=metadata or {},
            )
        except Exception as error:
            raise _incomplete(source, target, error) from error
    return MigrationResult(
        logical_name,
        source,
        target,
        manifest.identity,
        "published",
        cutover["epoch"],
        embedded_sources=stats.embedded,
        reused_sources=stats.reused,
        deleted_sources=deleted,
        dormant_sources=stats.dormant,
    )


async def list_embedding_generations(
    storage: QdrantStorage, logical_name: str | None = None
) -> list[GenerationInfo]:
    """List physical generations, by logical name and then newest first."""
    generations, _ = await _generation_inventory(storage, logical_name)
    return generations


async def _generation_inventory(
    storage: QdrantStorage, logical_name: str | None
) -> tuple[list[GenerationInfo], set[tuple[str, str]]]:
    client = await storage.get_client()
    aliases = {
        (alias.alias_name, alias.collection_name) for alias in (await client.get_aliases()).aliases
    }
    result = []
    for name in await storage.list_collections(prefix="vcgen_"):
        try:
            metadata = await storage.get_metadata(name)
            raw = _raw_manifest(metadata)
            if raw is None or not isinstance(raw.get("logical_name"), str):
                continue
            owner = raw["logical_name"]
            if logical_name is not None and owner != logical_name:
                continue
            points = (await client.count(name, exact=True)).count
        except Exception as error:
            if _is_not_found(error):  # Deleted since it was listed.
                continue
            raise
        try:
            manifest = _parse_manifest(metadata)
        except EmbeddingMigrationError:
            manifest = None
        result.append(
            GenerationInfo(
                collection=name,
                logical_name=owner,
                state=(manifest.state if manifest else None) or "unknown",
                active=(_alias_name(owner), name) in aliases,
                identity=manifest.identity if manifest else None,
                points=points,
                epoch=manifest.epoch if manifest else 0,
                source_collection=manifest.source if manifest else None,
                previous_collection=manifest.previous_collection if manifest else None,
                copied_sources=manifest.copied_sources if manifest else 0,
                total_sources=manifest.total_sources if manifest else 0,
                updated_at=raw.get("updated_at"),
            )
        )
    result.sort(key=lambda info: (info.active, info.epoch, info.updated_at or ""), reverse=True)
    return sorted(result, key=lambda info: info.logical_name), aliases


async def referenced_media(storage: QdrantStorage) -> set[str]:
    """Media digests that any collection's points reference.

    Every collection counts, including retained and building generations: a
    rollback or resumed build re-embeds from the same blobs.
    """
    client = await storage.get_client()
    found: set[str] = set()
    for name in await storage.list_collections():
        offset = None
        while True:
            try:
                records, offset = await client.scroll(
                    name,
                    limit=1000,
                    offset=offset,
                    with_payload=[EMBEDDING_SOURCE_KEY],
                    with_vectors=False,
                )
            except Exception as error:
                if _is_not_found(error):  # Deleted since it was listed.
                    break
                raise
            for record in records:
                found |= extract_media_shas(record.payload or {})
            if offset is None:
                break
    return found


async def prune_embedding_generations(
    storage: QdrantStorage,
    logical_name: str | None = None,
    *,
    keep_retained: int = 1,
    include_building: bool = False,
    dry_run: bool = True,
) -> list[GenerationInfo]:
    """Delete, or with ``dry_run`` only report, generations no longer needed.

    Keeps aliased generations, the ``keep_retained`` newest ready ones of each
    index, any index without an active generation, and any whose collection
    lock is held. The generation the active one replaced counts as newest.
    A finished build that was never published counts as building, since a
    migration resumes it.
    """
    if keep_retained < 0:
        raise ValueError("keep_retained must be non-negative")
    owners = {info.logical_name for info in await list_embedding_generations(storage, logical_name)}
    pruned: list[GenerationInfo] = []
    for owner in sorted(owners):
        scope = _lock_scope(storage, owner)
        async with AsyncExitStack() as stack:
            try:
                for name in (f"{scope}-build", scope):
                    await stack.enter_async_context(
                        async_file_lock(name, timeout=0, lock_dir=_lock_dir())
                    )
            except TimeoutError:
                logger.info("Not pruning %s: its collection lock is held", owner)
                continue
            for info in await _prunable(storage, owner, keep_retained, include_building):
                if not dry_run:
                    await storage.delete_collection(info.collection)
                pruned.append(info)
    return pruned


async def _prunable(
    storage: QdrantStorage, logical_name: str, keep_retained: int, include_building: bool
) -> list[GenerationInfo]:
    generations, observed = await _generation_inventory(storage, logical_name)
    client = await storage.get_client()
    aliases = {
        alias.alias_name: alias.collection_name for alias in (await client.get_aliases()).aliases
    }
    active = next((info for info in generations if info.active), None)
    if active is None or active.collection != aliases.get(_alias_name(logical_name)):
        return []
    # Keep every pin seen on either side of the inventory scan.
    aliased = set(aliases.values()) | {name for _, name in observed}
    unused = [info for info in generations if info.collection not in aliased]
    building = [
        info
        for info in unused
        if info.state == "building" or _is_unpublished(info.state, info.epoch, active.epoch)
    ]
    ready = [info for info in unused if info.state == "ready" and info not in building]
    ready.sort(key=lambda info: info.collection != active.previous_collection)
    removable = ready[keep_retained:]
    if include_building:
        removable += building
    return removable


async def resolve_shared_embedding_text(
    payload: dict[str, Any],
    *,
    glossary_store: Any = None,
) -> str:
    """Resolve retained fact text or verified source-backed shared content."""
    try:
        return await _resolve_shared(payload, glossary_store=glossary_store)
    except Exception as error:
        raise EmbeddingMigrationError(str(error)) from error
