"""Tests for glossary/indexer module."""

import json
import tempfile
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct, PointVectors, SparseVector

from vector_core.embeddings.client import EmbeddingClient, EmbeddingServiceError, EmbeddingSpan
from vector_core.embeddings.global_vocab import GlobalVocabulary
from vector_core.glossary import indexer as indexer_module
from vector_core.glossary.indexer import (
    GLOSSARY_CODEBASE_ID,
    GLOSSARY_PAYLOAD_INDEXES,
    GlossaryIndexer,
    _generate_embedding_content,
)
from vector_core.glossary.models import GlossaryEntry
from vector_core.glossary.store import GlossaryStore
from vector_core.settings import settings
from vector_core.storage.embedding_fragments import (
    FRAGMENT_KEY,
    fragment_id,
    fragment_point,
    source_hash,
)
from vector_core.storage.embedding_migration import active_embedding_collection
from vector_core.storage.fragment_recovery import FragmentGroupRecoveryError
from vector_core.storage.qdrant import QdrantStorage, generate_point_id


@pytest.fixture
def temp_db():
    """Create a temporary database for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def store(temp_db):
    """Create a GlossaryStore instance with temporary database."""
    s = GlossaryStore(db_path=temp_db / "glossary.db")
    yield s
    s.close()


@pytest.fixture
def mock_storage(temp_db, monkeypatch):
    """Create mock QdrantStorage."""
    monkeypatch.setattr(settings, "cache_dir", temp_db)
    storage = MagicMock()
    storage.url = "http://glossary-tests.invalid"
    storage.ensure_collection_with_indexes = AsyncMock(return_value=True)
    storage.upsert_batch = AsyncMock()
    storage.upsert_point = AsyncMock()
    storage.delete_by_filter = AsyncMock()
    storage.scroll_points = AsyncMock(return_value=[])
    storage.query_dense = AsyncMock(return_value=[])
    storage.create_point = MagicMock(return_value=MagicMock())
    storage.close = AsyncMock()
    storage.get_client = AsyncMock(
        return_value=SimpleNamespace(
            retrieve=AsyncMock(return_value=[]),
            upsert=storage.upsert_batch,
            scroll=AsyncMock(return_value=([], None)),
            delete=AsyncMock(),
        )
    )
    return storage


@pytest.fixture
def mock_embedder():
    """Create mock EmbeddingClient."""
    embedder = EmbeddingClient(dim=4096)
    # Return a fake 4096-dim embedding
    embedder.embed_single_cached = AsyncMock(return_value=[0.1] * 4096)
    embedder.embed_all = AsyncMock(
        side_effect=lambda texts, **kwargs: [[0.1] * 4096 for _ in texts]
    )
    return embedder


@pytest.fixture
def mock_vocab(temp_db):
    """Create mock GlobalVocabulary."""
    vocab = GlobalVocabulary(db_path=temp_db / "vocab.db")
    return vocab


@pytest.fixture
def mock_hybrid_searcher():
    """Create mock HybridSearcher."""
    searcher = MagicMock()
    searcher.search = AsyncMock(return_value=[])
    return searcher


@pytest.fixture
def migration(monkeypatch):
    state = SimpleNamespace(locked=False)

    @asynccontextmanager
    async def lock(storage, logical_name):
        assert not state.locked
        state.locked = True
        try:
            yield
        finally:
            state.locked = False

    async def ensure(*args, lock_held=False, **kwargs):
        assert lock_held == state.locked
        return SimpleNamespace(physical_name="test_generation", migrated=True)

    state.ensure = AsyncMock(side_effect=ensure)
    monkeypatch.setattr(indexer_module, "ensure_embedding_collection", state.ensure)
    monkeypatch.setattr(
        indexer_module, "active_embedding_collection", AsyncMock(return_value="test_collection")
    )
    monkeypatch.setattr(indexer_module, "embedding_collection_lock", lock)
    return state


@pytest.fixture
def indexer(store, mock_storage, mock_embedder, mock_vocab, mock_hybrid_searcher, *, migration):
    """Create a GlossaryIndexer with mocks."""
    idx = GlossaryIndexer(
        collection_name="test_collection",
        glossary_store=store,
        storage=mock_storage,
        embedder=mock_embedder,
        global_vocab=mock_vocab,
    )
    # Replace hybrid searcher with mock
    idx.hybrid_searcher = mock_hybrid_searcher
    return idx


class TestGenerateEmbeddingContent:
    """Tests for _generate_embedding_content helper."""

    def test_basic_content(self):
        """Should include term, expansion, and definition."""
        entry = GlossaryEntry(
            id=uuid4(),
            term="USAF",
            expansion="United States Air Force",
            definition="The air service branch",
            domain=None,
            aliases=[],
            created=datetime.now(UTC),
            modified=datetime.now(UTC),
        )

        content = _generate_embedding_content(entry)

        assert "USAF" in content
        assert "United States Air Force" in content
        assert "The air service branch" in content

    def test_includes_domain(self):
        """Should include domain if present."""
        entry = GlossaryEntry(
            id=uuid4(),
            term="USAF",
            expansion="United States Air Force",
            definition="The air service branch",
            domain="military",
            aliases=[],
            created=datetime.now(UTC),
            modified=datetime.now(UTC),
        )

        content = _generate_embedding_content(entry)
        assert "military" in content

    def test_includes_aliases(self):
        """Should include aliases."""
        entry = GlossaryEntry(
            id=uuid4(),
            term="USAF",
            expansion="United States Air Force",
            definition="The air service branch",
            domain=None,
            aliases=["Air Force", "US Air Force"],
            created=datetime.now(UTC),
            modified=datetime.now(UTC),
        )

        content = _generate_embedding_content(entry)
        assert "Air Force" in content
        assert "US Air Force" in content


class TestGlossaryIndexer:
    """Tests for GlossaryIndexer."""

    @pytest.mark.asyncio
    async def test_ensure_collection(self, indexer, mock_storage, migration):
        """Should resolve an embedding-compatible generation with indexes."""
        result = await indexer.ensure_collection()

        assert result is True
        assert migration.ensure.call_args.args[1] == "test_collection"
        assert migration.ensure.call_args.kwargs["payload_indexes"] == GLOSSARY_PAYLOAD_INDEXES

    @pytest.mark.asyncio
    async def test_index_all_empty(self, indexer, mock_storage, migration):
        """Should return 0 for empty store."""
        result = await indexer.index_all()

        assert result == 0
        mock_storage.upsert_batch.assert_not_called()
        migration.ensure.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_index_all_with_entries(self, indexer, store, mock_storage, mock_embedder):
        """Should index all entries."""
        store.create(
            term="API",
            expansion="Application Programming Interface",
            definition="A set of protocols",
        )
        store.create(
            term="SDK", expansion="Software Development Kit", definition="Tools for development"
        )

        result = await indexer.index_all()

        assert result == 2
        assert mock_storage.upsert_batch.await_count == 2
        # Should have called embedder for each entry
        assert mock_embedder.embed_all.await_count == 2

    @pytest.mark.asyncio
    async def test_index_entry(self, indexer, store, mock_storage, mock_embedder):
        """Should index single entry."""
        entry = store.create(
            term="API",
            expansion="Application Programming Interface",
            definition="A set of protocols",
        )

        await indexer.index_entry(entry.id)

        mock_storage.upsert_batch.assert_awaited_once()
        mock_embedder.embed_all.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_delete_entry_index(self, indexer, store, mock_storage):
        """Should delete entry from index."""
        entry = store.create(
            term="API",
            expansion="Application Programming Interface",
            definition="A set of protocols",
        )

        await indexer.delete_entry_index(entry.id)

        mock_storage.delete_by_filter.assert_called_once()

    @pytest.mark.asyncio
    async def test_search(self, indexer, mock_embedder):
        """Should perform hybrid semantic search."""
        await indexer.search("application interface")

        mock_embedder.embed_single_cached.assert_called_once_with(
            "application interface", role="query"
        )
        indexer.hybrid_searcher.search.assert_called_once()
        assert indexer.hybrid_searcher.search.call_args.kwargs["group_by"] == "glossary_id"

    @pytest.mark.asyncio
    async def test_search_with_domain_filter(self, indexer, mock_embedder):
        """Should pass domain filter to hybrid search."""
        await indexer.search("application interface", domain="tech")

        indexer.hybrid_searcher.search.assert_called_once()
        call_args = indexer.hybrid_searcher.search.call_args
        filter_conditions = call_args.kwargs.get("filter_conditions", [])
        # Should have type=glossary and domain=tech filters
        assert len(filter_conditions) == 2


class TestGlossaryIndexerPayload:
    """Tests for payload creation."""

    def test_payload_structure(self, indexer, store):
        """Should create correct payload structure."""
        entry = store.create(
            term="API",
            expansion="Application Programming Interface",
            definition="A set of protocols",
            domain="tech",
            aliases=["Interface"],
        )

        payload = indexer._create_payload(entry)

        assert payload["type"] == "glossary"
        assert payload["glossary_id"] == str(entry.id)
        assert payload["term"] == "API"
        assert payload["term_normalized"] == "api"
        assert payload["expansion"] == "Application Programming Interface"
        assert payload["domain"] == "tech"
        assert payload["aliases"] == ["Interface"]
        assert "created" in payload
        assert "modified" in payload
        assert "entry_hash" in payload

    def test_payload_truncates_definition(self, indexer, store):
        """Should truncate long definitions."""
        long_def = "x" * 5000
        entry = store.create(
            term="API",
            expansion="Application Programming Interface",
            definition=long_def,
        )

        payload = indexer._create_payload(entry)

        assert len(payload["definition"]) == 2000
        assert payload["embedding_text"] == _generate_embedding_content(entry)


class TestGenerationTargets:
    async def test_mutation_pins_target_under_lock(
        self, indexer, store, mock_storage, mock_embedder, migration
    ):
        entry = store.create("API", "Interface", "definition")

        async def embed(texts, *, role):
            assert migration.locked
            assert role == "document"
            return [[0.1] * 4096 for _ in texts]

        mock_embedder.embed_all.side_effect = embed
        await indexer.index_entry(entry.id)
        assert mock_storage.upsert_batch.call_args.args[0] == "test_generation"
        assert migration.ensure.call_args.kwargs["lock_held"] is True
        assert indexer.collection_name == "test_collection"
        assert not migration.locked

    async def test_each_read_resolves_a_fresh_target(self, indexer, migration):
        migration.ensure.side_effect = [
            SimpleNamespace(physical_name="first", migrated=False),
            SimpleNamespace(physical_name="second", migrated=True),
        ]
        await indexer.search("query")
        await indexer.search("query")
        assert [
            call.kwargs["collection"] for call in indexer.hybrid_searcher.search.call_args_list
        ] == ["first", "second"]
        assert indexer.collection_name == "test_collection"

    async def test_injected_generation_does_not_reenter_lock(
        self, indexer, store, mock_storage, migration
    ):
        entry = store.create("API", "Interface", "definition")
        indexer._generation = SimpleNamespace(physical_name="bound", migrated=False)
        migration.locked = True
        await indexer.index_entry(entry.id)
        migration.ensure.assert_not_awaited()
        assert mock_storage.upsert_batch.call_args.args[0] == "bound"


class TestIndexAllAgain:
    """index_all() over an index that already holds points, in an in-process Qdrant."""

    @pytest.fixture
    async def live(self, temp_db, store, mock_vocab, monkeypatch):
        """An index of three entries, each split into three fragments."""
        monkeypatch.setattr(settings, "cache_dir", temp_db)
        storage = QdrantStorage(url="http://glossary-tests.invalid", embedding_dim=2)
        storage._client = AsyncQdrantClient(location=":memory:")
        embedder = EmbeddingClient(model="A", dim=2)
        embedder.embed_single = AsyncMock(return_value=[1.0, 0.0])
        embedder.embed_all = AsyncMock(side_effect=lambda texts, **_: [[1.0, 0.0] for _ in texts])
        embedder.split_text = lambda text, **_: [
            EmbeddingSpan(start, end, text[start:end])
            for start, end in ((0, 2), (2, 5), (5, len(text)))
        ]
        indexer = GlossaryIndexer(
            "glossary_again", store, storage, embedder, global_vocab=mock_vocab
        )
        try:
            for name in ("alpha", "beta", "gamma"):
                store.create(name, name, name)
            assert await indexer.index_all() == 3
            embedder.embed_all.reset_mock()
            yield indexer
        finally:
            await storage.close()

    @staticmethod
    async def points(live, entry_id=None) -> dict:
        """The stored payloads by point ID, of one entry or of all."""
        collection = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        records, _ = await client.scroll(collection, limit=100, with_payload=True)
        return {
            record.id: record.payload
            for record in records
            if record.payload["type"] == "glossary"
            and entry_id in {None, record.payload["glossary_id"]}
        }

    @staticmethod
    def indexed(live) -> list[str]:
        """The terms that were embedded."""
        return [
            "".join(call.args[0]).split()[0] for call in live.embedder.embed_all.await_args_list
        ]

    async def test_unchanged_entries_are_skipped(self, live):
        before = await self.points(live)
        assert len(before) == 9
        assert await live.index_all() == 0
        assert self.indexed(live) == []
        assert await self.points(live) == before

    async def test_changed_entry_is_indexed(self, live, store):
        store.update(store.lookup("beta").id, definition="other")
        assert await live.index_all() == 1
        assert self.indexed(live) == ["beta"]
        assert await live.index_all() == 0

    @pytest.mark.parametrize(
        "damage",
        [
            "source missing",
            "source text changed",
            "source not a source",
            "fragment missing",
            "fragment twice",
            "fragment left over",
            "fragment marker malformed",
            "fragment of another source",
            "fragment of an older text",
            "fragment text changed",
            "fragment metadata changed",
            "gap between fragments",
            "dense vector missing",
            "sparse vector missing",
            "source under another ID",
        ],
    )
    async def test_damaged_fragment_group_is_replaced(self, live, store, damage):
        entry_id = str(store.lookup("beta").id)
        intact = await self.points(live)
        group = await self.points(live, entry_id)
        source, middle, last = sorted(group, key=lambda key: group[key][FRAGMENT_KEY]["index"])
        text = group[source]["embedding_text"]
        marker = group[middle][FRAGMENT_KEY]
        collection = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()

        older = source_hash("older text")
        changed = {
            "source text changed": (source, {"embedding_text": "another text"}),
            "source not a source": (source, {FRAGMENT_KEY: marker}),
            "fragment twice": (last, {FRAGMENT_KEY: marker}),
            "fragment marker malformed": (middle, {FRAGMENT_KEY: {}}),
            "fragment of another source": (middle, {FRAGMENT_KEY: {**marker, "parent_id": "x"}}),
            "fragment of an older text": (middle, {FRAGMENT_KEY: {**marker, "source_hash": older}}),
            "fragment text changed": (middle, {"content": "???"}),
            "fragment metadata changed": (middle, {"domain": "another"}),
        }
        deleted = {
            "source missing": [source],
            "fragment missing": [middle],
            "gap between fragments": [middle],
            "source under another ID": list(group),
        }
        added = {
            "fragment left over": {"source_hash": older},
            "gap between fragments": {"start": marker["start"] + 1},
        }
        if damage in changed:
            point_id, payload = changed[damage]
            await client.set_payload(collection, payload, points=[point_id])
        if damage in deleted:
            await client.delete(collection, deleted[damage])
        if damage in added:  # A fragment whose ID agrees with its marker
            lineage = {**marker, **added[damage]}
            start, end = lineage["start"], lineage["end"]
            point = PointStruct(
                id=fragment_id(source, lineage["source_hash"], start, end, lineage["index"]),
                payload={**group[middle], "content": text[start:end], FRAGMENT_KEY: lineage},
                vector={"dense": [0.0, 1.0]},
            )
            await client.upsert(collection, [point])
        if damage == "source under another ID":
            points = await fragment_point(
                live.embedder,
                point_id=1,
                payload=live._create_payload(store.lookup("beta")),
                sparse=SparseVector(indices=[], values=[]),
                vectorize=live.global_vocab.vectorize_document,
            )
            await client.upsert(collection, points)
        if "vector" in damage:
            await client.delete_vectors(collection, [damage.split()[0]], points=[last])
        assert (await self.points(live) == intact) == ("vector" in damage)
        live.embedder.embed_all.reset_mock()

        assert await live.index_all() == 1
        assert self.indexed(live) == ["beta"]
        assert await self.points(live) == intact
        assert await live.index_all() == 0

    async def test_damaged_group_stays_until_its_replacement_is_embedded(self, live, store):
        entry_id = str(store.lookup("beta").id)
        collection = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        *_, last = await self.points(live, entry_id)
        await client.set_payload(collection, {FRAGMENT_KEY: {}}, points=[last])
        damaged = await self.points(live)

        embed = live.embedder.embed_all.side_effect
        live.embedder.embed_all.side_effect = EmbeddingServiceError("embedding down")
        with pytest.raises(EmbeddingServiceError):
            await live.index_all()
        assert await self.points(live) == damaged

        live.embedder.embed_all.side_effect = embed
        upsert, client.upsert = client.upsert, AsyncMock(side_effect=OSError("storage down"))
        with pytest.raises(FragmentGroupRecoveryError):
            await live.index_all()
        assert await self.points(live) == damaged

        client.upsert = upsert
        assert await live.index_all() == 1
        assert await live.index_all() == 0

    @pytest.mark.parametrize("force", [False, True])
    async def test_points_of_other_types_stay(self, live, store, force):
        """Other points of a shared collection can refer to an entry."""
        entry, removed = store.lookup("beta"), store.lookup("gamma")
        collection = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        for point_id, entry_id in ((1, entry.id), (2, removed.id)):
            payload = {"type": "document", "glossary_id": str(entry_id)}
            point = PointStruct(id=point_id, payload=payload, vector={"dense": [0.0, 1.0]})
            await client.upsert(collection, [point])
        *_, last = await self.points(live, str(entry.id))
        await client.delete(collection, [last])
        store.delete(removed.id)
        assert await live.index_all(force=force) == (2 if force else 1)
        assert len(await self.points(live, str(removed.id))) == (0 if force else 3)
        await live.delete_entry_index(entry.id)
        assert await self.points(live, str(entry.id)) == {}
        assert len(await client.retrieve(collection, [1, 2])) == 2

    async def test_vocabulary_counts_the_tokens_that_are_stored(self, live, store, mock_vocab):
        """An earlier release may have indexed the entries that stay with other tokens."""

        def counted():
            frequencies = mock_vocab._get_doc_freq().items()
            contribution = {token: count for token, count in frequencies if count}
            return mock_vocab.get_codebase_doc_count(GLOSSARY_CODEBASE_ID), contribution

        collection = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        old = store.create("LLMs", "LLMs", "LLMs")
        assert await live.index_all() == 1
        mock_vocab.register_codebase("former", [{"ll", "ms"}])
        indices = sorted(mock_vocab._get_vocab()[token] for token in ("ll", "ms"))
        vector = {"sparse": SparseVector(indices=indices, values=[1.0, 1.0])}
        point_id = generate_point_id(f"glossary:{old.id}")
        await client.update_vectors(collection, [PointVectors(id=point_id, vector=vector)])
        mock_vocab.register_codebase("former", [])
        store.update(store.lookup("beta").id, definition="delta")

        embed = live.embedder.embed_all.side_effect
        live.embedder.embed_all.side_effect = EmbeddingServiceError("embedding down")
        before = {"alpha": 1, "beta": 1, "gamma": 1, "ll": 1, "ms": 1}
        for run in (live.index_all(), live.index_entry(store.lookup("beta").id)):
            with pytest.raises(EmbeddingServiceError):
                await run
            assert counted() == (4, before)

        live.embedder.embed_all.side_effect = embed
        assert await live.index_all() == 1
        assert counted() == (4, {**before, "delta": 1})

        # The points of a removed entry can be found until they are deleted.
        removed = store.lookup("gamma").id
        store.delete(removed)
        await live.index_entry(store.create("zeta", "zeta", "zeta").id)
        assert counted() == (5, {**before, "delta": 1, "zeta": 1})
        assert await live.index_all() == 0
        assert counted() == (5, {**before, "delta": 1, "zeta": 1})
        await live.delete_entry_index(removed)
        assert counted() == (4, {"alpha": 1, "beta": 1, "delta": 1, "ll": 1, "ms": 1, "zeta": 1})
        assert await live.index_all(force=True) == 4
        assert counted() == (4, {"alpha": 1, "beta": 1, "delta": 1, "llm": 1, "llms": 1, "zeta": 1})

        for entry in list(store.iter_all()):
            store.delete(entry.id)
            await live.delete_entry_index(entry.id)
        assert counted() == (0, {})

    async def test_failed_correction_of_the_vocabulary_hides_no_error(
        self, live, store, mock_vocab, monkeypatch
    ):
        register = MagicMock(side_effect=[None, OSError("disk full")])
        monkeypatch.setattr(mock_vocab, "register_codebase", register)
        live.embedder.embed_all.side_effect = EmbeddingServiceError("embedding down")
        with pytest.raises(EmbeddingServiceError, match="embedding down"):
            await live.index_all(force=True)
        assert register.call_count == 2

    @pytest.mark.parametrize("reverse", [False, True])
    async def test_points_that_name_another_entry_stay_with_theirs(self, live, store, reverse):
        intact = await self.points(live)
        names = ("alpha", "beta") if not reverse else ("beta", "alpha")
        wrong, right = (str(store.lookup(name).id) for name in names)
        source, middle, last = sorted(
            group := await self.points(live, wrong),
            key=lambda key: group[key][FRAGMENT_KEY]["index"],
        )
        collection = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        await client.set_payload(collection, {"glossary_id": right}, points=[source, middle, last])
        await client.set_payload(collection, {FRAGMENT_KEY: "broken"}, points=[last])
        assert await live.index_all() == 2
        assert await self.points(live) == intact
        assert await live.index_all() == 0

    @pytest.mark.parametrize("damage", [{}, {FRAGMENT_KEY: "broken"}])
    async def test_points_that_name_no_entry_stay_until_replaced(self, live, store, damage):
        intact = await self.points(live)
        collection = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        point_id = generate_point_id(f"glossary:{store.lookup('beta').id}")
        await client.set_payload(collection, {"glossary_id": None, **damage}, points=[point_id])
        embed = live.embedder.embed_all.side_effect
        live.embedder.embed_all.side_effect = EmbeddingServiceError("embedding down")
        with pytest.raises(EmbeddingServiceError):
            await live.index_all(force=True)
        assert (await self.points(live)).keys() == intact.keys()
        live.embedder.embed_all.side_effect = embed
        assert await live.index_all() == 1
        assert await self.points(live) == intact

    async def test_vector_of_another_vocabulary_is_replaced(self, live, store, mock_vocab):
        """The vocabulary starts anew if the cache directory is deleted."""
        conn = mock_vocab._get_conn()
        with conn:
            for table in ("vocabulary", "codebase_contributions", "codebase_doc_counts"):
                conn.execute(f"DELETE FROM {table}")
        mock_vocab._invalidate_cache()
        mock_vocab.register_codebase("notes", [{"other", "words", "first"}])
        assert await live.index_all() == 3
        assert await live.index_all() == 0

    async def test_force_indexes_everything_and_deletes_removed_entries(self, live, store):
        before = await self.points(live)
        removed = str(store.lookup("gamma").id)
        store.delete(store.lookup("gamma").id)
        assert await live.index_all(force=True) == 2
        assert sorted(self.indexed(live)) == ["alpha", "beta"]
        assert await self.points(live) == {
            point_id: payload
            for point_id, payload in before.items()
            if payload["glossary_id"] != removed
        }

    async def test_force_empties_the_index_of_an_empty_glossary(self, live, store):
        for entry in list(store.iter_all()):
            store.delete(entry.id)
        assert await live.index_all(force=True) == 0
        assert await self.points(live) == {}

    async def test_persistent_server_errors_end_the_run(self, live):
        """Waiting out the circuit for each entry would hold the collection lock for hours."""
        requests = []

        def respond(request):
            requests.append(json.loads(request.content)["input"])
            return httpx.Response(500, text="broken")

        live.embedder = EmbeddingClient(model="A", dim=2, document_retry_timeout=600)
        live.embedder.embed_single = AsyncMock(return_value=[1.0, 0.0])
        live.embedder._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        before = await self.points(live)
        try:
            with pytest.raises(EmbeddingServiceError):
                await live.index_all(force=True)
        finally:
            await live.embedder.close()
        assert len(requests) == 1
        assert await self.points(live) == before

    async def test_index_entry_replaces_the_retry_budget(self, live, store):
        entry = store.lookup("beta")
        await live.index_entry(entry.id)
        assert "retry_timeout" not in live.embedder.embed_all.await_args.kwargs
        await live.index_entry(entry.id, retry_timeout=10)
        assert live.embedder.embed_all.await_args.kwargs["retry_timeout"] == 10


class TestGlossaryIndexerConstants:
    """Tests for module constants."""

    def test_codebase_id(self):
        """Should have correct codebase ID."""
        assert GLOSSARY_CODEBASE_ID == "glossary"

    def test_payload_indexes(self):
        """Should have correct payload indexes."""
        field_names = [idx[0] for idx in GLOSSARY_PAYLOAD_INDEXES]
        assert "type" in field_names
        assert "term_normalized" in field_names
        assert "domain" in field_names
