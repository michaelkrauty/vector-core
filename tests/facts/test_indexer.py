"""Tests for facts/indexer module (FactIndexer.index_all / index_fact).

These focus on the indexer processing the COMPLETE fact corpus:
- index_all and the vocabulary rebuild must not be capped at 50 facts.
- the GlobalVocabulary must be registered from every fact, not just the
  incremental batch (register_codebase replaces the whole contribution).
"""

import asyncio
import json
import sqlite3
import tempfile
import threading
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import CountResult, PointStruct, PointVectors, Record, SparseVector

from vector_core.embeddings.client import EmbeddingClient, EmbeddingServiceError
from vector_core.embeddings.global_vocab import GlobalVocabulary
from vector_core.facts import indexer as indexer_module
from vector_core.facts.database import FactStore
from vector_core.facts.indexer import FACTS_CODEBASE_ID, FactIndexer, generate_fact_text
from vector_core.facts.models import FactSource, SourceStatus, SourceType
from vector_core.settings import settings
from vector_core.storage import fragment_recovery
from vector_core.storage.embedding_fragments import FRAGMENT_KEY, is_derived_fragment
from vector_core.storage.embedding_migration import (
    active_embedding_collection,
    embedding_collection_lock,
)
from vector_core.storage.fragment_recovery import FragmentGroupRecoveryError
from vector_core.storage.qdrant import QdrantConnectionError, QdrantStorage, generate_point_id


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def store(temp_dir):
    s = FactStore(db_path=temp_dir / "facts.db")
    yield s
    s.close()


@pytest.fixture
def vocab(temp_dir):
    """A real GlobalVocabulary so doc-count assertions exercise real state."""
    return GlobalVocabulary(db_path=temp_dir / "vocab.db")


def _records(*payloads):
    """A mocked scroll_records() over points with these payloads."""
    vector = {"sparse": SparseVector(indices=[], values=[])}

    async def scroll(*args, **kwargs):
        for index, payload in enumerate(payloads):
            yield Record(id=index, payload=payload, vector=vector)

    return MagicMock(side_effect=scroll)


@pytest.fixture
def mock_storage(temp_dir, monkeypatch):
    monkeypatch.setattr(settings, "cache_dir", temp_dir)
    storage = MagicMock()
    storage.url = "http://facts-tests.invalid"
    storage.collection_exists = AsyncMock(return_value=True)
    storage.create_collection = AsyncMock()
    storage.ensure_payload_indexes = AsyncMock()
    storage.upsert_batch = AsyncMock()
    storage.delete_by_filter = AsyncMock()
    storage.delete_points = AsyncMock()
    storage.scroll_records = _records()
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
    embedder = EmbeddingClient(dim=4096)
    embedder.embed_single_cached = AsyncMock(return_value=[0.1] * 4096)
    embedder.embed_all = AsyncMock(
        side_effect=lambda texts, **kwargs: [[0.1] * 4096 for _ in texts]
    )
    return embedder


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
    monkeypatch.setattr(indexer_module, "embedding_collection_lock", lock)
    return state


@pytest.fixture
def indexer(store, mock_storage, mock_embedder, vocab, migration):
    return FactIndexer(
        fact_store=store,
        storage=mock_storage,
        embedder=mock_embedder,
        global_vocab=vocab,
        collection_name="test_facts",
    )


def _make_facts(store: FactStore, n: int) -> list:
    """Create n distinct facts in the store."""
    return [store.create(f"subject_{i}", "relates_to", f"object_{i}") for i in range(n)]


class TestIndexAllCompleteCorpus:
    """index_all must index every fact, not just the 50 most recent."""

    @pytest.mark.asyncio
    async def test_indexes_more_than_fifty_facts(self, indexer, store, mock_storage):
        """A store with >50 facts indexes all of them (was capped at 50 by
        list_summaries' default limit)."""
        _make_facts(store, 60)

        result = await indexer.index_all(force=True)

        assert result["total"] == 60
        assert result["indexed"] == 60
        # _index_fact upserts one point per fact
        assert mock_storage.upsert_batch.await_count == 60

    @pytest.mark.asyncio
    async def test_vocabulary_trained_on_all_facts(self, indexer, store, vocab):
        """GlobalVocabulary document count reflects every fact, not 50."""
        _make_facts(store, 60)

        await indexer.index_all(force=True)

        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 60

    @pytest.mark.asyncio
    async def test_emptying_store_clears_fact_vocabulary(self, indexer, store, vocab):
        """Deleting the last fact and reindexing clears the facts vocabulary
        contribution; otherwise the doc count and IDF stay skewed and
        index_fact() skips retraining on the next add."""
        facts = _make_facts(store, 3)
        await indexer.index_all(force=True)
        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 3

        for f in facts:
            store.delete(f.id)
        result = await indexer.index_all(force=True)

        assert result["total"] == 0
        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 0


class TestIncrementalVocabularyCorpus:
    """Incremental index_all must register vocabulary from the full corpus."""

    @pytest.mark.asyncio
    async def test_incremental_registers_full_corpus_not_just_new(
        self, indexer, store, vocab, mock_storage
    ):
        """register_codebase replaces the whole 'facts' contribution, so an
        incremental run that registered only the new facts' tokens dropped the
        vocabulary document count to the size of the incremental batch."""
        initial = _make_facts(store, 3)
        await indexer.index_all(force=True)
        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 3

        # The first three facts are now "already indexed".
        mock_storage.scroll_records = _records(
            *({"fact_id": str(f.id), "modified": f.modified.isoformat()} for f in initial)
        )
        # Add two more facts and run an incremental pass.
        _make_facts_extra = [
            store.create("subject_new_a", "relates_to", "object_new_a"),
            store.create("subject_new_b", "relates_to", "object_new_b"),
        ]
        assert len(_make_facts_extra) == 2
        mock_storage.upsert_batch.reset_mock()

        result = await indexer.index_all(force=False)

        # Vocabulary reflects all five facts, not just the two new ones.
        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 5
        # Only the two new facts are upserted (incremental optimization intact).
        assert result["total"] == 5
        assert result["indexed"] == 2
        assert mock_storage.upsert_batch.await_count == 2


class TestRebuildVocabularyCompleteCorpus:
    """An empty contribution is rebuilt from every stored fact, not a capped scan."""

    async def test_rebuild_reads_past_the_scroll_result_cap(self, live, store, vocab, monkeypatch):
        _make_facts(store, 7)
        await live.index_all(force=True)
        vocab.register_codebase(FACTS_CODEBASE_ID, [])
        monkeypatch.setattr(settings, "scroll_max_results", 3)

        target = await active_embedding_collection(live.storage, live.logical_name)
        await live._rebuild_vocabulary(target)

        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 7


class TestIndexAllRobustness:
    """index_all must tolerate individual bad facts and never delete before
    the corpus has been read."""

    @pytest.mark.asyncio
    async def test_skips_fact_whose_tokenization_fails(
        self, indexer, store, vocab, mock_storage, monkeypatch
    ):
        facts = [
            store.create("poison", "relates_to", "value"),
            store.create("good", "relates_to", "value2"),
        ]
        delete_stale = AsyncMock(return_value={})
        monkeypatch.setattr(indexer, "_delete_stale_facts", delete_stale)

        real_tokenize = vocab.tokenize

        def flaky_tokenize(text):
            if "poison" in text:
                raise RuntimeError("tokenizer blew up")
            return real_tokenize(text)

        monkeypatch.setattr(vocab, "tokenize", flaky_tokenize)

        result = await indexer.index_all(force=True)

        assert (result["total"], result["indexed"], result["failed"]) == (2, 1, 1)
        # Unlike a fact that is gone, it keeps the point of an earlier run.
        delete_stale.assert_awaited_once()
        assert delete_stale.await_args.args[1] == {str(fact.id) for fact in facts}
        assert mock_storage.upsert_batch.await_count == 1
        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 1

    @pytest.mark.asyncio
    async def test_force_does_not_delete_when_corpus_read_fails(
        self, indexer, store, mock_storage, monkeypatch
    ):
        """A force reindex must read the corpus before clearing points, so a
        read failure leaves the existing index intact."""

        def boom():
            raise RuntimeError("db locked")
            yield  # pragma: no cover  (make boom a generator)

        monkeypatch.setattr(store, "iter_all", boom)

        with pytest.raises(RuntimeError, match="db locked"):
            await indexer.index_all(force=True)

        mock_storage.delete_by_filter.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_force_empty_store_clears_stale_points(self, indexer, mock_storage):
        """force=True with no readable facts still clears stale fact points, so a
        force rebuild never leaves deleted facts searchable."""
        result = await indexer.index_all(force=True)

        assert result["total"] == 0
        mock_storage.delete_by_filter.assert_awaited()


class TestIndexFactAtomic:
    """index_fact must not delete the existing point before re-indexing: the
    point id is stable per fact, so the upsert overwrites in place. Pre-deleting
    would drop the fact from search if the subsequent embed/upsert fails."""

    @pytest.mark.asyncio
    async def test_index_fact_does_not_pre_delete(self, indexer, store, monkeypatch):
        fact = store.create("a", "rel", "b")
        indexer._delete_fact_point = AsyncMock()
        indexer._index_fact = AsyncMock()
        indexer._ensure_global_vocab = AsyncMock()
        indexer.ensure_collection = AsyncMock()
        # Pretend the vocab is already trained so index_fact does not retrain.
        monkeypatch.setattr(
            indexer.global_vocab,
            "get_codebase_doc_count",
            MagicMock(return_value=1),
        )

        await indexer.index_fact(fact)

        # The upsert (inside _index_fact) overwrites the stable-id point; no
        # pre-delete that could strand the fact on a transient upsert failure.
        indexer._delete_fact_point.assert_not_called()
        indexer._index_fact.assert_awaited_once()
        assert indexer._index_fact.await_args.args == (fact, "test_generation")


class TestGenerationTargets:
    async def test_force_rebuild_reads_and_upserts_one_generation(
        self, indexer, store, mock_storage, mock_embedder, migration
    ):
        fact = store.create("subject", "relates_to", "object", context="x" * 5000)

        async def embed(texts, *, role):
            assert migration.locked
            assert role == "document"
            return [[0.1] * 4096 for _ in texts]

        mock_embedder.embed_all.side_effect = embed
        await indexer.index_all(force=True)
        client = await mock_storage.get_client()
        assert {call.args[0] for call in client.scroll.await_args_list} == {"test_generation"}
        mock_storage.delete_by_filter.assert_not_awaited()
        assert mock_storage.upsert_batch.call_args.args[0] == "test_generation"
        point = mock_storage.upsert_batch.call_args.args[1][0]
        assert point.payload["content"] == mock_embedder.embed_all.call_args.args[0][0]
        assert point.payload["embedding_text_field"] == "content"
        assert fact.context in point.payload["content"]
        assert indexer.collection_name == "test_facts"
        assert not migration.locked

    async def test_incremental_scan_uses_resolved_target(self, indexer, mock_storage):
        await indexer.index_all()
        assert mock_storage.scroll_records.call_args.args[0] == "test_generation"

    async def test_delete_uses_resolved_target(self, indexer, store, mock_storage, migration):
        fact = store.create("subject", "relates_to", "object")
        await indexer.delete_fact_index(fact.id)
        assert mock_storage.delete_by_filter.call_args.args[0] == "test_generation"
        assert migration.ensure.call_args.kwargs["lock_held"] is True

    async def test_injected_generation_does_not_reenter_lock(
        self, indexer, store, mock_storage, migration
    ):
        fact = store.create("subject", "relates_to", "object")
        indexer._generation = SimpleNamespace(physical_name="bound", migrated=False)
        migration.locked = True
        await indexer.index_fact(fact)
        migration.ensure.assert_not_awaited()
        assert mock_storage.upsert_batch.call_args.args[0] == "bound"


# ---------------------------------------------------------------------------
# Single-fact vocabulary accounting (index_fact / delete_fact_index)
# ---------------------------------------------------------------------------


@pytest.fixture
async def qdrant(temp_dir, monkeypatch):
    """In-process Qdrant, so read-back sees exactly what earlier writes stored."""
    monkeypatch.setattr(settings, "cache_dir", temp_dir)
    storage = QdrantStorage(url="http://facts-vocab-tests.invalid", embedding_dim=2)
    storage._client = AsyncQdrantClient(location=":memory:")
    try:
        yield storage
    finally:
        await storage.close()


def _live_indexer(store, storage, vocab, *, budget=None, name="facts_vocab"):
    embedder = EmbeddingClient(model="A", dim=2, max_input_bytes=budget)
    # Every embedding entry point is stubbed, identity probing included: these
    # tests must never reach a real embedding service.
    embedder.embed_single = AsyncMock(return_value=[1.0, 0.0])
    embedder.embed_single_cached = AsyncMock(return_value=[1.0, 0.0])
    embedder.embed_all = AsyncMock(side_effect=lambda texts, **kwargs: [[1.0, 0.0] for _ in texts])
    return FactIndexer(
        fact_store=store,
        storage=storage,
        embedder=embedder,
        global_vocab=vocab,
        collection_name=name,
    )


@pytest.fixture
def live(store, qdrant, vocab):
    return _live_indexer(store, qdrant, vocab)


def _facts_vocab(vocab):
    """The facts contribution as ``(doc_count, nonzero doc_freqs)``.

    Vocabulary indices are append-only, so a retired term keeps its row at
    doc_freq 0; only the nonzero frequencies describe the indexed corpus.
    """
    doc_freq = {token: freq for token, freq in vocab._get_doc_freq().items() if freq}
    return vocab.get_codebase_doc_count(FACTS_CODEBASE_ID), doc_freq


async def _fact_points(indexer, fact_id):
    target = await active_embedding_collection(indexer.storage, indexer.logical_name)
    client = await indexer.storage.get_client()
    points, _ = await client.scroll(target, limit=1000, with_payload=True, with_vectors=True)
    return [point for point in points if (point.payload or {}).get("fact_id") == str(fact_id)]


async def _contribution_of_stored_points(indexer, vocab):
    """``_facts_vocab`` as the stored canonical fact points call for it.

    Read straight from Qdrant, independently of the indexer's own read-back.
    """
    target = await active_embedding_collection(indexer.storage, indexer.logical_name)
    client = await indexer.storage.get_client()
    points, _ = await client.scroll(target, limit=1000, with_payload=True)
    canonical = [
        point.payload
        for point in points
        if point.payload.get("type") == "fact" and not is_derived_fragment(point.payload)
    ]
    doc_freq = Counter(
        token for payload in canonical for token in set(vocab.tokenize(payload["content"]))
    )
    return len(canonical), dict(doc_freq)


def _fail_embedding(indexer, error, *, after=0):
    """Let ``after`` embedding calls succeed, then raise ``error`` once."""
    real = indexer.embedder.embed_all.side_effect
    calls = []

    def embed(texts, **kwargs):
        calls.append(texts)
        if len(calls) == after + 1:
            raise error
        return real(texts, **kwargs)

    indexer.embedder.embed_all.side_effect = embed


async def _cancel_during_post_commit_cleanup(monkeypatch, awaitable):
    """Cancel ``awaitable`` while its first stored write removes its journal.

    That is the one point where a cancellation follows a write that landed.
    """
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    real_remove = fragment_recovery._remove_journal
    calls = []

    def blocked_remove(path):
        calls.append(path)
        if len(calls) == 1:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(timeout=5), "journal removal was never released"
        return real_remove(path)

    monkeypatch.setattr(fragment_recovery, "_remove_journal", blocked_remove)
    task = asyncio.ensure_future(awaitable)
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        task.cancel()
        barrier = asyncio.Event()
        loop.call_soon(barrier.set)
        await barrier.wait()
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert caught.type is asyncio.CancelledError
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


def _fail_first_vocab_write(monkeypatch, vocab):
    """Fail only the first update_codebase_incremental call; delegate the rest.

    A mock that failed every call would also make an erroneous compensation
    fail, letting a test pass for the wrong reason.
    """
    real = vocab.update_codebase_incremental
    calls = []

    def side_effect(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(*args, **kwargs)

    update = MagicMock(side_effect=side_effect)
    monkeypatch.setattr(vocab, "update_codebase_incremental", update)
    return update


class TestSingleFactVocabulary:
    """index_fact / delete_fact_index keep the facts vocabulary contribution in
    step with the indexed facts after the first training (issue #33)."""

    async def test_repeated_updates_keep_doc_count_and_retire_dropped_terms(
        self, live, store, vocab
    ):
        fact = store.create("kestrel", "hunts", "voles", context="zebracorn")
        store.create("heron", "eats", "fish")
        await live.index_all(force=True)
        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 2

        for context in ("walrus", "narwhal", "manatee", "dugong", "beluga"):
            fact = store.update(fact.id, context=context)
            await live.index_fact(fact)

        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 2
        doc_freq = vocab._get_doc_freq()
        for retired in ("zebracorn", "walrus", "narwhal", "manatee", "dugong"):
            assert doc_freq.get(retired) == 0, retired
        assert doc_freq["beluga"] == 1
        # Terms in every revision are counted once, not once per edit.
        assert doc_freq["kestrel"] == 1

    async def test_new_term_reaches_the_sparse_vector_of_the_fact_that_introduced_it(
        self, live, store, vocab
    ):
        fact = store.create("kestrel", "hunts", "voles")
        store.create("heron", "eats", "fish")
        await live.index_all(force=True)
        assert "quokkaesque" not in vocab._get_vocab()

        fact = store.update(fact.id, context="quokkaesque")
        await live.index_fact(fact)

        assert vocab._get_doc_freq().get("quokkaesque") == 1
        (point,) = await _fact_points(live, fact.id)
        assert point.payload["content"] == generate_fact_text(fact)
        assert vocab._get_vocab()["quokkaesque"] in point.vector["sparse"].indices

    async def test_add_then_delete_round_trips_the_contribution(self, live, store, vocab):
        first = store.create("kestrel", "hunts", "voles")
        # An empty contribution is trained from the store, which already holds
        # the fact; no delta on top, or it would be counted twice.
        await live.index_fact(first)
        before = _facts_vocab(vocab)
        assert before[0] == 1

        added = store.create("axolotl", "lives_in", "lakes")
        await live.index_fact(added)
        doc_count, doc_freq = _facts_vocab(vocab)
        assert doc_count == 2
        assert doc_freq.get("axolotl") == 1

        await live.delete_fact_index(added.id)
        assert await _fact_points(live, added.id) == []
        assert _facts_vocab(vocab) == before
        assert vocab._get_doc_freq()["axolotl"] == 0

    async def test_deleting_an_unindexed_fact_changes_nothing(self, live, store, vocab):
        store.create("kestrel", "hunts", "voles")
        await live.index_all(force=True)
        unindexed = store.create("axolotl", "lives_in", "lakes")
        before = _facts_vocab(vocab)

        await live.delete_fact_index(unindexed.id)
        await live.delete_fact_index(uuid4())

        assert _facts_vocab(vocab) == before

    async def test_failed_delete_retires_nothing(self, live, store, vocab, monkeypatch):
        store.create("kestrel", "hunts", "voles")
        doomed = store.create("axolotl", "lives_in", "lakes")
        await live.index_all(force=True)
        before = _facts_vocab(vocab)
        monkeypatch.setattr(
            live.storage,
            "delete_by_filter",
            AsyncMock(side_effect=RuntimeError("delete failed")),
        )

        with pytest.raises(RuntimeError, match="delete failed"):
            await live.delete_fact_index(doomed.id)

        assert _facts_vocab(vocab) == before
        assert len(await _fact_points(live, doomed.id)) == 1

    @pytest.mark.parametrize("stage", ["embed", "upsert"])
    @pytest.mark.parametrize("existing", [True, False], ids=["update", "new"])
    async def test_failed_write_after_the_delta_compensates_exactly(
        self, live, vocab, monkeypatch, stage, existing
    ):
        store = live.fact_store
        fact = store.create("kestrel", "hunts", "voles", context="meadow")
        await live.index_all(force=True)
        if existing:
            fact = store.update(fact.id, context="quokkaesque")
        else:
            fact = store.create("axolotl", "lives_in", "lakes", context="quokkaesque")
        before = _facts_vocab(vocab)
        stored_before = [point.payload for point in await _fact_points(live, fact.id)]

        error: type[Exception]
        if stage == "embed":
            error = EmbeddingServiceError
            live.embedder.embed_all.side_effect = EmbeddingServiceError("embedding down")
        else:
            error = RuntimeError
            client = await live.storage.get_client()
            real_upsert = client.upsert
            calls = []

            async def upsert(*args, **kwargs):
                calls.append(args)
                if len(calls) == 1:
                    raise RuntimeError("upsert failed")
                return await real_upsert(*args, **kwargs)

            monkeypatch.setattr(client, "upsert", upsert)
        update = MagicMock(wraps=vocab.update_codebase_incremental)
        monkeypatch.setattr(vocab, "update_codebase_incremental", update)

        with pytest.raises(error):
            await live.index_fact(fact)

        # The forward delta reached the database and was then inverted.
        assert update.call_count == 2
        assert _facts_vocab(vocab) == before
        assert [point.payload for point in await _fact_points(live, fact.id)] == stored_before

    async def test_vocabulary_write_failure_still_indexes_the_fact(
        self, live, store, vocab, monkeypatch
    ):
        store.create("kestrel", "hunts", "voles")
        await live.index_all(force=True)
        before = _facts_vocab(vocab)
        update = _fail_first_vocab_write(monkeypatch, vocab)
        added = store.create("axolotl", "lives_in", "lakes")

        await live.index_fact(added)

        assert update.call_count == 1
        assert _facts_vocab(vocab) == before
        (point,) = await _fact_points(live, added.id)
        assert point.payload["content"] == generate_fact_text(added)

    async def test_unapplied_delta_is_never_compensated(self, live, store, vocab, monkeypatch):
        store.create("kestrel", "hunts", "voles")
        await live.index_all(force=True)
        before = _facts_vocab(vocab)
        update = _fail_first_vocab_write(monkeypatch, vocab)
        live.embedder.embed_all.side_effect = EmbeddingServiceError("embedding down")
        added = store.create("axolotl", "lives_in", "lakes")

        with pytest.raises(EmbeddingServiceError):
            await live.index_fact(added)

        # Later calls reach the real method, so inverting the delta that never
        # landed would subtract a document and tokens that were never added.
        assert update.call_count == 1
        assert _facts_vocab(vocab) == before

    async def test_point_without_stored_text_still_counts_as_indexed(self, live, store, vocab):
        fact = store.create("kestrel", "hunts", "voles")
        store.create("heron", "eats", "fish")
        await live.index_all(force=True)
        # A point that tells none of its tokens: no readable fact text, no sparse vector.
        target = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        await client.delete_payload(
            target,
            keys=["content", "embedding_text_field", "embedding_fragment"],
            points=[generate_point_id(f"fact:{fact.id}")],
        )
        await client.delete_vectors(
            target, vectors=["sparse"], points=[generate_point_id(f"fact:{fact.id}")]
        )

        fact = store.update(fact.id, context="orchard")
        await live.index_fact(fact)

        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 2
        assert vocab._get_doc_freq().get("orchard") == 1
        # Its unreadable old tokens stay counted until a force rebuild repairs them.
        await live.index_all(force=True)
        assert vocab._get_doc_freq()["kestrel"] == 1

    async def test_fragment_children_are_not_read_back_as_fact_text(self, store, qdrant, vocab):
        live = _live_indexer(store, qdrant, vocab, budget=64)
        fact = store.create("kestrel", "hunts", "voles", context="alpha " * 30 + "tailneedle")
        store.create("heron", "eats", "decoyterm")
        await live.index_all(force=True)
        children = [
            point
            for point in await _fact_points(live, fact.id)
            if is_derived_fragment(point.payload)
        ]
        assert children
        # A child holds a dense slice of the fact (which may split a word), not
        # its vocabulary document. Plant a term only another fact contributes.
        target = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        await client.set_payload(target, payload={"content": "decoyterm"}, points=[children[0].id])

        fact = store.update(fact.id, context="beta")
        await live.index_fact(fact)

        doc_freq = vocab._get_doc_freq()
        assert doc_freq["decoyterm"] == 1
        assert doc_freq["alpha"] == 0
        assert doc_freq.get("beta") == 1


class TestContributionTracksStoredFacts:
    """The facts contribution describes the facts with stored points, not the
    facts in the store, on every path (PR review of #33)."""

    async def test_first_write_counts_only_stored_facts(self, live, store, vocab):
        first = store.create("kestrel", "hunts", "voles")
        second = store.create("falcon", "hunts", "mice")

        await live.index_fact(first)
        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 1
        await live.index_fact(second)

        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 2
        assert vocab._get_doc_freq()["hunts"] == 2
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)

    async def test_empty_contribution_is_rebuilt_from_stored_points(self, live, store, vocab):
        fact = store.create("kestrel", "hunts", "voles", context="meadow")
        store.create("heron", "eats", "fish")
        await live.index_all(force=True)
        # A failed write leaves the store ahead of the stored point, and then
        # the vocabulary is reset.
        fact = store.update(fact.id, context="orchard")
        vocab.register_codebase(FACTS_CODEBASE_ID, [])

        await live.index_fact(store.create("axolotl", "lives_in", "lakes"))
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)
        await live.index_fact(fact)

        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)
        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 3
        assert vocab._get_doc_freq()["orchard"] == 1
        assert vocab._get_doc_freq()["meadow"] == 0

    async def test_vocabulary_failure_on_an_empty_contribution_still_indexes(
        self, live, store, vocab, monkeypatch
    ):
        fact = store.create("kestrel", "hunts", "voles")
        locked = sqlite3.OperationalError("database is locked")
        monkeypatch.setattr(vocab, "register_codebase", MagicMock(side_effect=locked))
        update = _fail_first_vocab_write(monkeypatch, vocab)

        await live.index_fact(fact)

        assert update.call_count == 1
        (point,) = await _fact_points(live, fact.id)
        assert point.payload["content"] == generate_fact_text(fact)

    @pytest.mark.parametrize("force", [True, False], ids=["force", "incremental"])
    async def test_index_all_retires_a_fact_whose_write_failed(self, live, store, vocab, force):
        store.create("kestrel", "hunts", "voles")
        store.create("heron", "eats", "fish")
        _fail_embedding(live, EmbeddingServiceError("embedding down"), after=1)

        result = await live.index_all(force=force)

        assert result["indexed"] == 1
        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 1
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)
        # The retry adds the fact once, not on top of a registration it never earned.
        await live.index_all()
        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 2
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)

    async def test_index_fact_retry_after_a_failed_index_all_counts_once(self, live, store, vocab):
        store.create("kestrel", "hunts", "voles")
        doomed = store.create("axolotl", "lives_in", "lakes")
        real = live.embedder.embed_all.side_effect

        def embed(texts, **kwargs):
            if any("axolotl" in text for text in texts):
                raise EmbeddingServiceError("embedding down")
            return real(texts, **kwargs)

        live.embedder.embed_all.side_effect = embed
        await live.index_all(force=True)
        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 1
        assert vocab._get_doc_freq()["axolotl"] == 0

        live.embedder.embed_all.side_effect = real
        await live.index_fact(doomed)

        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 2
        assert vocab._get_doc_freq()["axolotl"] == 1
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)

    @pytest.mark.parametrize("abort", ["storage", "recovery"])
    async def test_aborted_index_all_retires_every_unwritten_fact(
        self, live, store, vocab, temp_dir, abort
    ):
        _make_facts(store, 4)
        error = (
            QdrantConnectionError("storage down")
            if abort == "storage"
            else FragmentGroupRecoveryError(
                temp_dir / "recovery.json", RuntimeError("write"), RuntimeError("rollback")
            )
        )
        # The first fact is written, the second aborts the pass, and the last
        # two are never attempted; all three were registered up front.
        _fail_embedding(live, error, after=1)

        with pytest.raises(type(error)):
            await live.index_all(force=True)

        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 1
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)

    async def test_failed_incremental_scan_reads_points_back_before_retiring(
        self, live, store, vocab, monkeypatch
    ):
        store.create("kestrel", "hunts", "voles")
        await live.index_all(force=True)
        store.create("axolotl", "lives_in", "lakes")
        # The scan fails, so both facts are reindexed, and both writes fail:
        # kestrel keeps its earlier point, axolotl never had one.
        real_scan = live._stored_fact_tokens
        scans = []

        async def flaky_scan(collection, fact_id=None, **kwargs):
            scans.append(fact_id)
            if len(scans) == 1:
                raise RuntimeError("scroll failed")
            return await real_scan(collection, fact_id, **kwargs)

        monkeypatch.setattr(live, "_stored_fact_tokens", flaky_scan)
        live.embedder.embed_all.side_effect = EmbeddingServiceError("embedding down")

        result = await live.index_all()

        assert result["indexed"] == 0
        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 1
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)

    async def test_incremental_index_all_registers_the_text_points_hold(self, live, store, vocab):
        fact = store.create("kestrel", "hunts", "voles", context="meadow")
        await live.index_all(force=True)
        # A failed single write leaves the store ahead of the stored point.
        fact = store.update(fact.id, context="orchard")
        store.create("axolotl", "lives_in", "lakes")

        await live.index_all()
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)
        await live.index_fact(fact)

        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)
        assert vocab._get_doc_freq()["orchard"] == 1
        assert vocab._get_doc_freq()["meadow"] == 0


class TestPointsOfAnEarlierRelease:
    """Release 1.14 split names differently, so today's split of a stored text is not what
    it registered. Retiring or replacing such a point must count exactly its old tokens out."""

    TEXT_TOKENS_OF_1_14 = {"get", "user", "runs", "rt", "entity"}

    @pytest.fixture
    async def old_fact(self, live, store, vocab):
        """A fact indexed by 1.14, next to a document of another codebase."""
        fact = store.create("getUser", "runs", "RTX3090")
        await live.index_fact(fact)
        assert set(vocab.tokenize(generate_fact_text(fact))) != self.TEXT_TOKENS_OF_1_14
        vocab.register_codebase(FACTS_CODEBASE_ID, [self.TEXT_TOKENS_OF_1_14])
        vocab.register_codebase("notes", [{"user", "rtx"}])
        indices = vocab._get_vocab()
        await self._store_sparse(live, fact, [indices[t] for t in self.TEXT_TOKENS_OF_1_14])
        return fact

    @staticmethod
    async def _store_sparse(live, fact, indices):
        target = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        vector = SparseVector(indices=sorted(indices), values=[1.0] * len(indices))
        point_id = generate_point_id(f"fact:{fact.id}")
        await client.update_vectors(
            target, points=[PointVectors(id=point_id, vector={"sparse": vector})]
        )

    @staticmethod
    def _assert_counts(vocab, facts):
        """The contribution is exactly these token sets, and other codebases kept theirs."""
        documents = [{"user", "rtx"}, *facts]
        frequencies = Counter(token for tokens in documents for token in tokens)
        assert _facts_vocab(vocab) == (len(facts), dict(frequencies))
        assert vocab.average_length == sum(map(len, documents)) / len(documents)

    async def test_deletion_retires_the_tokens_it_was_indexed_with(self, live, vocab, old_fact):
        self._assert_counts(vocab, [self.TEXT_TOKENS_OF_1_14])
        await live.delete_fact_index(old_fact.id)
        self._assert_counts(vocab, [])

    async def test_update_replaces_the_tokens_it_was_indexed_with(
        self, live, store, vocab, old_fact
    ):
        fact = store.update(old_fact.id, context="maxRetries")
        await live.index_fact(fact)
        self._assert_counts(vocab, [set(vocab.tokenize(generate_fact_text(fact)))])

    async def test_failed_update_keeps_the_tokens_it_was_indexed_with(
        self, live, store, vocab, old_fact
    ):
        live.embedder.embed_all.side_effect = EmbeddingServiceError("embedding down")
        with pytest.raises(EmbeddingServiceError):
            await live.index_fact(store.update(old_fact.id, context="maxRetries"))
        self._assert_counts(vocab, [self.TEXT_TOKENS_OF_1_14])

    async def test_incremental_run_mixes_both_and_a_forced_one_does_not(
        self, live, store, vocab, old_fact
    ):
        new_fact = store.create("kestrel", "hunts", "voles")
        new_tokens = set(vocab.tokenize(generate_fact_text(new_fact)))
        assert (await live.index_all())["indexed"] == 1
        self._assert_counts(vocab, [self.TEXT_TOKENS_OF_1_14, new_tokens])
        await live.index_all(force=True)
        self._assert_counts(vocab, [set(vocab.tokenize(generate_fact_text(old_fact))), new_tokens])

    @pytest.mark.parametrize("vector", ["missing", "of another vocabulary"])
    async def test_text_decides_without_a_usable_sparse_vector(self, live, store, vocab, vector):
        vocab.register_codebase("notes", [{"user", "rtx"}])
        fact = store.create("getUser", "runs", "RTX3090")
        await live.index_fact(fact)
        if vector == "missing":
            target = await active_embedding_collection(live.storage, live.logical_name)
            client = await live.storage.get_client()
            await client.delete_vectors(
                target, vectors=["sparse"], points=[generate_point_id(f"fact:{fact.id}")]
            )
        else:
            await self._store_sparse(live, fact, [10_000, 10_001])
        await live.delete_fact_index(fact.id)
        self._assert_counts(vocab, [])


class TestStaleFacts:
    """An incremental run indexes again what no longer matches the store."""

    async def test_change_of_a_source_status_reaches_the_index(self, live, store):
        source = FactSource(source_type=SourceType.DOCUMENT, content_hash="report")
        fact = store.create("kestrel", "hunts", "voles", source=source)
        store.create("heron", "eats", "fish")
        await live.index_all()
        assert (await live.index_all())["indexed"] == 0

        store.update_source_status(content_hash="report", new_status=SourceStatus.MODIFIED)
        assert (await live.index_all())["indexed"] == 1
        [point] = await _fact_points(live, fact.id)
        assert point.payload["has_modified_source"] is True

    async def test_vector_of_another_vocabulary_is_replaced(self, live, store, vocab):
        """The vocabulary starts anew if the cache directory is deleted."""
        facts = _make_facts(store, 2)
        await live.index_all()
        conn = vocab._get_conn()
        with conn:
            for table in ("vocabulary", "codebase_contributions", "codebase_doc_counts"):
                conn.execute(f"DELETE FROM {table}")
        vocab._invalidate_cache()
        vocab.register_codebase("notes", [{f"word{i}" for i in range(20)}])
        assert (await live.index_all())["indexed"] == 2
        assert (await live.index_all())["indexed"] == 0
        for fact in facts:
            [point] = await _fact_points(live, fact.id)
            tokens = set(vocab.get_tokens_by_indices(point.vector["sparse"].indices).values())
            assert tokens == set(vocab.tokenize(generate_fact_text(fact)))

    async def test_point_without_a_modification_stamp_is_replaced(self, live, store):
        facts = _make_facts(store, 2)
        await live.index_all()
        target = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        point_id = generate_point_id(f"fact:{facts[0].id}")
        await client.delete_payload(target, keys=["modified"], points=[point_id])

        assert (await live.index_all())["indexed"] == 1
        [point] = await _fact_points(live, facts[0].id)
        assert point.payload["modified"] == facts[0].modified.isoformat()
        assert (await live.index_all())["indexed"] == 0


async def test_persistent_server_errors_stop_index_all(store, qdrant, vocab, monkeypatch):
    """HTTP 500 can concern a single fact, but not one after another: waiting out the
    circuit for each remaining fact would hold the collection lock for hours."""
    waits = AsyncMock()
    monkeypatch.setattr("vector_core.embeddings.client.asyncio.sleep", waits)
    requests = []

    def respond(request):
        texts = json.loads(request.content)["input"]
        if texts == ["x"]:  # The identity probe
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})
        requests.extend(texts)
        return httpx.Response(500, text="broken")

    live = _live_indexer(store, qdrant, vocab)
    live._embedder = EmbeddingClient(
        model="A", dim=2, global_concurrency=0, document_retry_timeout=600
    )
    live.embedder._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        _make_facts(store, 12)
        result = await live.index_all()
    finally:
        await live.embedder.close()

    assert len(requests) == 5  # The circuit breaker's threshold
    waits.assert_not_awaited()
    assert (result["total"], result["indexed"], result["failed"]) == (12, 0, 12)
    assert _facts_vocab(vocab) == (0, {})


async def test_index_fact_replaces_the_retry_budget(live, store):
    fact = store.create("kestrel", "hunts", "voles")
    await live.index_fact(fact)
    assert "retry_timeout" not in live.embedder.embed_all.await_args.kwargs
    await live.index_fact(fact, retry_timeout=10)
    assert live.embedder.embed_all.await_args.kwargs["retry_timeout"] == 10


class TestCancellationAccounting:
    """A cancellation is compensated unless it follows a stored write."""

    @pytest.mark.parametrize("existing", [True, False], ids=["update", "new"])
    async def test_cancellation_after_the_write_is_stored_keeps_the_delta(
        self, live, vocab, monkeypatch, existing
    ):
        store = live.fact_store
        fact = store.create("kestrel", "hunts", "voles", context="meadow")
        await live.index_all(force=True)
        if existing:
            fact = store.update(fact.id, context="quokkaesque")
        else:
            fact = store.create("axolotl", "lives_in", "lakes", context="quokkaesque")

        await _cancel_during_post_commit_cleanup(monkeypatch, live.index_fact(fact))

        (point,) = await _fact_points(live, fact.id)
        assert point.payload["content"] == generate_fact_text(fact)
        assert vocab._get_doc_freq().get("quokkaesque") == 1
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)

    async def test_cancellation_before_the_write_still_compensates(self, live, store, vocab):
        store.create("kestrel", "hunts", "voles")
        await live.index_all(force=True)
        before = _facts_vocab(vocab)
        live.embedder.embed_all.side_effect = asyncio.CancelledError()
        added = store.create("axolotl", "lives_in", "lakes")

        with pytest.raises(asyncio.CancelledError):
            await live.index_fact(added)

        assert _facts_vocab(vocab) == before
        assert await _fact_points(live, added.id) == []

    async def test_index_all_cancelled_after_a_stored_write_keeps_that_fact(
        self, live, store, vocab, monkeypatch
    ):
        _make_facts(store, 3)

        await _cancel_during_post_commit_cleanup(monkeypatch, live.index_all(force=True))

        assert vocab.get_codebase_doc_count(FACTS_CODEBASE_ID) == 1
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)


class TestForceRebuild:
    async def test_embedding_outage_keeps_existing_facts(self, live, store, vocab):
        facts = _make_facts(store, 2)
        await live.index_all(force=True)
        before = [await _fact_points(live, fact.id) for fact in facts]
        store.update(facts[0].id, context="orchard")
        live.embedder.embed_all.side_effect = EmbeddingServiceError("embedding down")

        result = await live.index_all(force=True)

        assert result["indexed"] == 0
        assert [await _fact_points(live, fact.id) for fact in facts] == before
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)

    async def test_only_facts_missing_from_the_store_are_deleted(self, live, store, vocab):
        kept, gone = _make_facts(store, 2)
        await live.index_all(force=True)
        store.delete(gone.id)

        await live.index_all(force=True)

        assert len(await _fact_points(live, kept.id)) == 1
        assert await _fact_points(live, gone.id) == []
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)

    @pytest.mark.parametrize("named", [True, False])
    async def test_malformed_marker_is_repaired_only_after_embedding(
        self, live, store, vocab, named
    ):
        fact = _make_facts(store, 1)[0]
        await live.index_all(force=True)
        target = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        point_id = generate_point_id(f"fact:{fact.id}")
        damage = {FRAGMENT_KEY: "broken", **({} if named else {"fact_id": None})}
        await client.set_payload(target, damage, points=[point_id])
        embed = live.embedder.embed_all.side_effect
        live.embedder.embed_all.side_effect = EmbeddingServiceError("embedding down")
        await live.index_all(force=True)
        # Its ID tells whose it is even if it names no fact.
        assert len(await client.retrieve(target, [point_id])) == 1
        live.embedder.embed_all.side_effect = embed

        assert (await live.index_all(force=True))["indexed"] == 1

        stored = await _fact_points(live, fact.id)
        assert len(stored) == 1
        assert stored[0].payload[FRAGMENT_KEY]["count"] == 1
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)

    async def test_points_of_other_types_stay(self, live, store):
        """Other points of a shared collection can refer to a fact."""
        kept, gone = _make_facts(store, 2)
        await live.index_all(force=True)
        target = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        for index, fact in enumerate((kept, gone), start=1):
            payload = {"type": "document", "fact_id": str(fact.id)}
            point = PointStruct(id=index, payload=payload, vector={"dense": [0.0, 1.0]})
            await client.upsert(target, [point])
        damage = {FRAGMENT_KEY: "broken"}
        await client.set_payload(target, damage, points=[generate_point_id(f"fact:{kept.id}")])
        store.delete(gone.id)
        assert (await live.index_all(force=True))["indexed"] == 1
        assert await client.count(target) == CountResult(count=4)
        await live.delete_fact_index(kept.id)
        assert await client.count(target) == CountResult(count=3)
        assert len(await client.retrieve(target, [1, 2])) == 2

    async def test_documents_that_name_a_fact_do_not_count_as_it(self, live, store, vocab):
        fact = _make_facts(store, 1)[0]
        target = (await live._ensure_generation()).physical_name
        client = await live.storage.get_client()
        payload = {"type": "document", "fact_id": str(fact.id), "content": "walrus"}
        vocab.register_codebase("notes", [{"walrus"}])
        await client.upsert(target, [PointStruct(id=1, payload=payload, vector={"dense": [0, 1]})])
        await live.index_fact(fact)
        assert _facts_vocab(vocab)[1]["walrus"] == 1

    @pytest.mark.parametrize("damage", ["unmarked", "broken", "of another fact"])
    async def test_forced_run_replaces_damaged_fragments(self, store, qdrant, vocab, damage):
        """Whatever their markers and payloads say, and also if the fact has another text by now."""
        live = _live_indexer(store, qdrant, vocab, budget=30)
        facts = [store.create(name, "is", "long " * 12) for name in ("kestrel", "heron")]
        await live.index_all(force=True)

        async def payloads(fact):
            return {point.id: point.payload for point in await _fact_points(live, fact.id)}

        before = {fact.id: await payloads(fact) for fact in facts}
        assert min(map(len, before.values())) > 1
        target = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        for fact, other in (facts, facts[::-1]):
            stored = before[fact.id]
            child = next(key for key in stored if stored[key][FRAGMENT_KEY]["index"])
            if damage == "unmarked":
                await client.delete_payload(target, [FRAGMENT_KEY], points=[child])
            else:
                await client.set_payload(target, {FRAGMENT_KEY: "broken"}, points=[child])
            if damage == "of another fact":
                await client.set_payload(target, {"fact_id": str(other.id)}, points=[child])
        changed = store.update(facts[0].id, context="longer " * 6)

        assert (await live.index_all(force=True))["indexed"] == 2
        assert await payloads(facts[1]) == before[facts[1].id]
        stored = (await payloads(changed)).values()
        assert {len(stored)} == {payload[FRAGMENT_KEY]["count"] for payload in stored}
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)

    async def test_fact_with_a_broken_marker_still_counts(self, live, store, vocab):
        fact = _make_facts(store, 1)[0]
        await live.index_all(force=True)
        before = _facts_vocab(vocab)
        target = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        point_id = generate_point_id(f"fact:{fact.id}")
        await client.set_payload(target, {FRAGMENT_KEY: "broken"}, points=[point_id])
        live.embedder.embed_all.side_effect = EmbeddingServiceError("embedding down")
        for force in (True, False):
            assert (await live.index_all(force=force))["failed"] == 1
            assert _facts_vocab(vocab) == before

    async def test_malformed_points_stay_if_their_replacement_fails(self, live, store):
        fact = _make_facts(store, 1)[0]
        await live.index_all(force=True)
        target = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        point_id = generate_point_id(f"fact:{fact.id}")
        await client.set_payload(target, {FRAGMENT_KEY: "broken"}, points=[point_id])
        before = await _fact_points(live, fact.id)
        upsert, attempts = client.upsert, []

        async def fail_once(*args, **kwargs):
            attempts.append(args)
            if len(attempts) == 1:
                raise OSError("storage down")
            return await upsert(*args, **kwargs)

        client.upsert = fail_once
        assert (await live.index_all(force=True))["failed"] == 1
        assert await _fact_points(live, fact.id) == before

    async def test_healthy_points_survive_other_value_errors(self, live, store, monkeypatch):
        fact = _make_facts(store, 1)[0]
        await live.index_all(force=True)
        before = await _fact_points(live, fact.id)
        monkeypatch.setattr(
            indexer_module, "upsert_fragment_group", AsyncMock(side_effect=ValueError("other"))
        )
        assert (await live.index_all(force=True))["indexed"] == 0
        assert await _fact_points(live, fact.id) == before

    @pytest.mark.parametrize("fact_id", [None, 7])
    async def test_points_without_a_fact_id_are_deleted(self, live, store, fact_id):
        _make_facts(store, 1)
        await live.index_all(force=True)
        target = await active_embedding_collection(live.storage, live.logical_name)
        client = await live.storage.get_client()
        payload = {"type": "fact", **({} if fact_id is None else {"fact_id": fact_id})}
        await client.upsert(
            target,
            [
                PointStruct(
                    id=123,
                    vector={"dense": [1.0, 0.0], "sparse": SparseVector(indices=[], values=[])},
                    payload=payload,
                )
            ],
        )
        await live.index_all(force=True)
        assert await client.retrieve(target, [123]) == []

    async def test_aborted_force_rebuild_keeps_vocab_aligned_after_deleted_fact(
        self, live, store, vocab, monkeypatch
    ):
        kept, removed = _make_facts(store, 2)
        await live.index_all(force=True)
        store.delete(removed.id)

        monkeypatch.setattr(
            live,
            "_index_fact",
            AsyncMock(side_effect=QdrantConnectionError("storage down mid-rebuild")),
        )
        with pytest.raises(QdrantConnectionError):
            await live.index_all(force=True)

        assert await _fact_points(live, removed.id) == []
        assert len(await _fact_points(live, kept.id)) == 1
        assert _facts_vocab(vocab) == await _contribution_of_stored_points(live, vocab)


async def test_bound_read_does_not_wait_for_the_collection_lock(live):
    first = await live._read_generation()
    held, release = asyncio.Event(), asyncio.Event()

    async def writer():
        async with embedding_collection_lock(live.storage, live.logical_name):
            held.set()
            await release.wait()

    task = asyncio.create_task(writer())
    try:
        await held.wait()
        assert await asyncio.wait_for(live._read_generation(), timeout=10) == first
    finally:
        release.set()
        await task
