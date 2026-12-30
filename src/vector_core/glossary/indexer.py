"""Glossary indexer using GlobalVocabulary for sparse vectors."""

import logging
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from functools import partial
from typing import Any
from uuid import UUID

from vector_core.embeddings.client import EmbeddingClient, EmbeddingSpan
from vector_core.embeddings.global_vocab import GlobalVocabulary
from vector_core.glossary.models import GlossaryEntry
from vector_core.glossary.store import GlossaryStore
from vector_core.storage.embedding_fragments import (
    FRAGMENT_KEY,
    check_fragment_group,
    fragment_child_payload,
    fragment_marker,
    fragment_point,
    upsert_fragment_group,
)
from vector_core.storage.embedding_migration import (
    CollectionGeneration,
    active_embedding_collection,
    current_embedding_binding,
    embedding_collection_lock,
    ensure_embedding_collection,
)
from vector_core.storage.embedding_sources import resolve_shared_embedding_text
from vector_core.storage.hybrid import HybridSearcher
from vector_core.storage.models import (
    FieldCondition,
    Filter,
    HasVectorCondition,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    Record,
)
from vector_core.storage.qdrant import QdrantStorage, generate_point_id, sparse_indices
from vector_core.utils.hashing import hash_content

logger = logging.getLogger(__name__)

# Codebase ID for GlobalVocabulary registration
GLOSSARY_CODEBASE_ID = "glossary"

# Payload indexes for glossary entries
GLOSSARY_PAYLOAD_INDEXES = [
    ("type", PayloadSchemaType.KEYWORD),
    ("glossary_id", PayloadSchemaType.KEYWORD),
    ("term_normalized", PayloadSchemaType.KEYWORD),
    ("domain", PayloadSchemaType.KEYWORD),
]


_GLOSSARY_POINTS = FieldCondition(key="type", match=MatchValue(value="glossary"))


def _point_id(entry_id: UUID | str) -> str:
    return generate_point_id(f"glossary:{entry_id}")


def _ids(records: list[Record]) -> list[Any]:
    return [record.id for record in records]


def _generate_embedding_content(entry: GlossaryEntry) -> str:
    """Generate content string for embedding."""
    parts = [entry.term, entry.expansion, entry.definition]
    if entry.domain:
        parts.append(entry.domain)
    if entry.aliases:
        parts.extend(entry.aliases)
    return " ".join(parts)


class GlossaryIndexer:
    """
    Indexes glossary entries into Qdrant for semantic search.

    Uses type="glossary" in payload for filtering.
    Requires GlobalVocabulary for sparse vectors.

    Two-pass indexing pattern:
    1. Collect tokens from all entries and register with GlobalVocabulary
    2. Generate embeddings and sparse vectors, upsert to Qdrant
    """

    def __init__(
        self,
        collection_name: str,
        glossary_store: GlossaryStore | None = None,
        storage: QdrantStorage | None = None,
        embedder: EmbeddingClient | None = None,
        global_vocab: GlobalVocabulary | None = None,
        *,
        generation: CollectionGeneration | None = None,
        text_resolver: Callable[[dict[str, Any]], Awaitable[str | None]] | None = None,
        finalize_candidate: Callable[[str], Awaitable[None]] | None = None,
    ):
        """
        Initialize glossary indexer.

        Args:
            collection_name: Qdrant collection name
            glossary_store: GlossaryStore instance (creates default if None)
            storage: QdrantStorage instance (creates default if None)
            embedder: EmbeddingClient instance (creates default if None)
            global_vocab: GlobalVocabulary instance (creates default if None)
            generation: Operation-scoped target. The caller must hold the logical
                collection lock for this indexer's entire lifetime.
            text_resolver: Optional resolver for all types sharing the collection.
            finalize_candidate: Optional candidate rebuild before publication.
        """
        self.collection_name = collection_name
        self.logical_name = collection_name
        self._generation = generation
        self._text_resolver = text_resolver or self._resolve_embedding_text
        self._finalize_candidate = finalize_candidate
        self.glossary_store = glossary_store or GlossaryStore()
        self.storage = storage or QdrantStorage()
        self.embedder = embedder or EmbeddingClient()
        self.global_vocab = global_vocab or GlobalVocabulary()
        self.hybrid_searcher = HybridSearcher(self.storage)

    async def ensure_collection(self) -> bool:
        """
        Ensure collection exists with required indexes.

        Returns:
            True if collection was created, False if existed
        """
        if self._generation is not None:
            return False
        async with embedding_collection_lock(self.storage, self.logical_name):
            previous = await active_embedding_collection(self.storage, self.logical_name)
            generation = await self._ensure_generation(lock_held=True)
            return generation.physical_name != previous

    async def _resolve_embedding_text(self, payload: dict[str, Any]) -> str:
        return await resolve_shared_embedding_text(payload, glossary_store=self.glossary_store)

    async def _ensure_generation(self, *, lock_held: bool = False) -> CollectionGeneration:
        if self._generation is not None:
            return self._generation
        return await ensure_embedding_collection(
            self.storage,
            self.logical_name,
            self.embedder,
            self._text_resolver,
            payload_indexes=GLOSSARY_PAYLOAD_INDEXES,
            lock_held=lock_held,
            finalize_candidate=self._finalize_candidate,
            vectorize=self.global_vocab.vectorize_document,
        )

    async def _read_generation(self) -> CollectionGeneration:
        """Resolve a read target without waiting for the collection lock when possible.

        A client already bound to the current generation reads it without the
        lock (current_embedding_binding()), so a search does not wait for a
        write in progress. Otherwise this binds under the lock and ensures the
        glossary payload indexes, as every bind did before. Those indexes are
        keyword indexes that speed up filtering; a read on a generation that
        lacks one still filters correctly.
        """
        if self._generation is not None:
            return self._generation
        current = await current_embedding_binding(self.storage, self.logical_name, self.embedder)
        if current is not None:
            return current
        return await self._ensure_generation()

    @asynccontextmanager
    async def collection_operation(self) -> AsyncIterator[CollectionGeneration]:
        """Resolve before source mutation and retain the lock through vector writes."""
        if self._generation is not None:
            yield self._generation
        else:
            async with embedding_collection_lock(self.storage, self.logical_name):
                generation = await self._ensure_generation(lock_held=True)
                yield generation

    @asynccontextmanager
    async def _mutation_target(self) -> AsyncIterator[str]:
        async with self.collection_operation() as generation:
            yield generation.physical_name

    async def index_all(self, force: bool = False) -> int:
        """
        Index all glossary entries.

        Uses two-pass pattern:
        1. Collect tokens from all entries
        2. Register codebase with GlobalVocabulary
        3. Generate embeddings and sparse vectors
        4. Upsert to Qdrant

        Args:
            force: If True, reindex all entries even if unchanged, and delete the
                points of entries no longer in the store

        Returns:
            Number of entries indexed
        """
        async with self._mutation_target() as collection:
            return await self._index_all(collection, force=force)

    async def _index_all(self, collection: str, *, force: bool = False) -> int:
        entries = list(self.glossary_store.iter_all())
        stored = await self._stored_groups(collection, entries)
        if force:
            for removed in stored.keys() - {str(entry.id) for entry in entries}:
                await self.storage.delete_points(collection, _ids(stored.pop(removed)))
            outdated = entries
        else:
            without_dense = Filter(must_not=[HasVectorCondition(has_vector="dense")])
            bare = {
                record.id
                async for record in self.storage.scroll_records(
                    collection, [_GLOSSARY_POINTS, without_dense], payload_fields=["type"]
                )
            }
            outdated = [
                entry
                for entry in entries
                if not self._is_current(entry, stored.get(str(entry.id), []), bare)
            ]
        await self._index_entries(collection, outdated, stored)
        logger.info(f"Indexed {len(outdated)} glossary entries")
        return len(outdated)

    async def _stored_groups(
        self, collection: str, entries: Iterable[GlossaryEntry]
    ) -> dict[str, list[Record]]:
        """The stored points of every entry, with their payloads and sparse vectors.

        A damaged payload can name no entry or another one, so its ID and lineage
        count first. ``entries`` are those in the store; others can have points too.
        """
        owners: dict[Any, str] = {_point_id(entry.id): str(entry.id) for entry in entries}
        groups: dict[str, list[Record]] = defaultdict(list)
        async for record in self.storage.scroll_records(
            collection, [_GLOSSARY_POINTS], with_vectors=["sparse"]
        ):
            payload = record.payload or {}
            try:
                parent = (fragment_marker(payload) or {}).get("parent_id")
            except ValueError:
                parent = None
            owner = owners.get(record.id) or owners.get(parent)
            groups[owner or str(payload.get("glossary_id"))].append(record)
        return dict(groups)

    def _is_current(self, entry: GlossaryEntry, group: list[Record], bare: set[Any]) -> bool:
        """Whether these are the points that indexing the entry now would store.

        ``bare`` has the IDs of points without a dense vector.
        """
        payload = self._create_payload(entry)
        text = payload["embedding_text"]
        try:
            markers = [fragment_marker(record.payload or {}) or {} for record in group]
            group = [group[i] for i in sorted(range(len(group)), key=lambda i: markers[i]["index"])]
            check_fragment_group(group)
        except (IndexError, KeyError, ValueError):
            return False
        if group[0].id != _point_id(entry.id):
            return False
        for index, record in enumerate(group):
            stored = dict(record.payload or {})
            marker = stored.pop(FRAGMENT_KEY)
            start, end = marker["start"], marker["end"]
            span = EmbeddingSpan(start, end, text[start:end])
            if (
                stored != (fragment_child_payload(payload, span) if index else payload)
                or self.global_vocab.vector_tokens(
                    span.text if index else text, sparse_indices(record)
                )
                is None
                or record.id in bare
            ):
                return False
        return True

    async def _index_entries(
        self,
        collection: str,
        entries: list[GlossaryEntry],
        stored: dict[str, list[Record]],
        *,
        retry_timeout: float | None = None,
    ) -> None:
        """Replace the points of these entries, given all stored ones.

        The first failure ends it, so an outage is not waited out for every entry.
        """
        # An earlier release may have indexed the others with other tokens, which still count.
        held = self._held_tokens(stored)
        new = {
            str(entry.id): set(self.global_vocab.tokenize(_generate_embedding_content(entry)))
            for entry in entries
        }
        self.global_vocab.register_codebase(GLOSSARY_CODEBASE_ID, list((held | new).values()))
        found = {record_id for group in stored.values() for record_id in _ids(group)}
        written: set[Any] = set()
        unwritten = set(new)
        try:
            for entry in entries:
                entry_id = str(entry.id)
                points = await self._entry_points(entry, retry_timeout=retry_timeout)
                ids = {point.id for point in points}
                # A damaged point can have counted as this entry's, but be another's by now.
                replaced: set[Any] = {*_ids(stored.get(entry_id, [])), *(ids & found)} - written
                await upsert_fragment_group(
                    self.storage,
                    collection,
                    points,
                    replace=replaced,
                    on_commit=partial(unwritten.discard, entry_id),
                )
                written |= ids
        finally:
            if unwritten:  # They keep the points they had, if any.
                self._correct_vocabulary(
                    held | {key: tokens for key, tokens in new.items() if key not in unwritten}
                )

    def _correct_vocabulary(self, tokens: dict[str, set[str]]) -> None:
        """Register what is stored after a change. As the change stands, a failure is logged."""
        try:
            self.global_vocab.register_codebase(GLOSSARY_CODEBASE_ID, list(tokens.values()))
        except Exception:
            logger.warning("Failed to correct the glossary vocabulary", exc_info=True)

    def _held_tokens(self, stored: dict[str, list[Record]]) -> dict[str, set[str]]:
        """The tokens each stored entry was registered with, those of its canonical point."""
        return {
            entry_id: self.global_vocab.registered_tokens(
                str((record.payload or {}).get("embedding_text", "")), sparse_indices(record)
            )
            for entry_id, group in stored.items()
            for record in group
            if record.id == _point_id(entry_id)
        }

    async def _entry_points(
        self, entry: GlossaryEntry, *, retry_timeout: float | None = None
    ) -> list[PointStruct]:
        """Embed one entry, whose tokens are registered already."""
        content = _generate_embedding_content(entry)
        return await fragment_point(
            self.embedder,
            point_id=_point_id(entry.id),
            payload=self._create_payload(entry),
            sparse=self.global_vocab.vectorize_document(content),
            text=content,
            vectorize=self.global_vocab.vectorize_document,
            retry_timeout=retry_timeout,
        )

    async def index_entry(self, entry_id: UUID, *, retry_timeout: float | None = None) -> None:
        """
        Index a single entry.

        For glossary (small corpus), always re-registers all vocabulary
        to ensure IDF is accurate.

        Args:
            entry_id: UUID of the entry to index
            retry_timeout: Seconds to keep retrying while the embedding service is
                unavailable, which holds the collection lock. Default from the
                embedder, whose budget is meant for bulk indexing.
        """
        async with self._mutation_target() as collection:
            await self._index_entry(entry_id, collection, retry_timeout=retry_timeout)

    async def _index_entry(
        self, entry_id: UUID, collection: str, *, retry_timeout: float | None = None
    ) -> None:
        entry = self.glossary_store.read(entry_id)
        stored = await self._stored_groups(collection, self.glossary_store.iter_all())
        await self._index_entries(collection, [entry], stored, retry_timeout=retry_timeout)

    async def delete_entry_index(self, entry_id: UUID) -> None:
        """
        Delete an entry from the index.

        Args:
            entry_id: UUID of the entry to delete
        """
        async with self._mutation_target() as collection:
            await self.storage.delete_by_filter(
                collection=collection,
                field="glossary_id",
                value=str(entry_id),
                conditions=[_GLOSSARY_POINTS],
            )
            stored = await self._stored_groups(collection, self.glossary_store.iter_all())
            self._correct_vocabulary(self._held_tokens(stored))

    async def search(
        self,
        query: str,
        domain: str | None = None,
        limit: int = 10,
    ) -> list[dict]:
        """
        Semantic search for glossary entries.

        Args:
            query: Search query
            domain: Optional domain filter
            limit: Maximum results

        Returns:
            List of matching entries with scores
        """
        generation = await self._read_generation()
        # Generate query vectors
        dense_query = await self.embedder.embed_single_cached(query, role="query")
        sparse_query = self.global_vocab.vectorize_query(query)

        # Build filter conditions
        filter_conditions = [FieldCondition(key="type", match=MatchValue(value="glossary"))]
        if domain:
            filter_conditions.append(FieldCondition(key="domain", match=MatchValue(value=domain)))

        # Query using hybrid search with RRF fusion
        results = await self.hybrid_searcher.search(
            collection=generation.physical_name,
            dense_query=dense_query,
            sparse_query=sparse_query,
            limit=limit,
            filter_conditions=filter_conditions,
            group_by="glossary_id",
        )

        markers = [fragment_marker(result.payload or {}) for result in results]
        parent_ids = list(
            dict.fromkeys(
                marker["parent_id"] for marker in markers if marker and marker["index"] > 0
            )
        )
        parents = {}
        if parent_ids:
            client = await self.storage.get_client()
            # Hydrate final winners only, without fetching their complete raw
            # embedding source or duplicating display fields onto stored children.
            records = await client.retrieve(
                generation.physical_name,
                ids=parent_ids,
                with_payload=["type", "glossary_id", "expansion", "definition", FRAGMENT_KEY],
                with_vectors=False,
            )
            parents = {record.id: record.payload or {} for record in records}

        output = []
        for result, marker in zip(results, markers, strict=True):
            payload = dict(result.payload or {})
            if marker and marker["index"] > 0:
                parent = parents.get(marker["parent_id"], {})
                parent_marker = fragment_marker(parent)
                if (
                    parent.get("type") != "glossary"
                    or parent.get("glossary_id") != payload.get("glossary_id")
                    or parent_marker is None
                    or parent_marker["index"] != 0
                    or parent_marker["parent_id"] != marker["parent_id"]
                    or parent_marker["source_hash"] != marker["source_hash"]
                ):
                    raise ValueError("Glossary fragment has no matching canonical source")
                for field in ("expansion", "definition"):
                    if not isinstance(parent.get(field), str):
                        raise ValueError(f"Canonical glossary source has no {field}")
                    payload[field] = parent[field]
            output.append({**payload, "score": result.score})
        return output

    @staticmethod
    def _create_payload(entry: GlossaryEntry) -> dict:
        """Create Qdrant payload for an entry."""
        return {
            "type": "glossary",
            "glossary_id": str(entry.id),
            "term": entry.term,
            "term_normalized": entry.term.lower(),
            "expansion": entry.expansion,
            "definition": entry.definition[
                :2000
            ],  # Compact presentation; raw input is retained below.
            "domain": entry.domain,
            "aliases": entry.aliases,
            "embedding_text": _generate_embedding_content(entry),
            "created": entry.created.isoformat(),
            "modified": entry.modified.isoformat(),
            "entry_hash": hash_content(f"{entry.term}|{entry.expansion}|{entry.definition}"),
        }

    async def close(self) -> None:
        """Close resources safely."""
        if self.storage is not None:
            await self.storage.close()
        if self.global_vocab is not None:
            self.global_vocab.close()
        if self.glossary_store is not None:
            self.glossary_store.close()
