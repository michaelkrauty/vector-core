"""Tests for GlobalVocabulary (cross-codebase sparse vector search)."""

import concurrent.futures
import math
import random
import sqlite3
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from vector_core.embeddings import global_vocab as global_vocab_module
from vector_core.embeddings.global_vocab import SCHEMA_VERSION, GlobalVocabulary
from vector_core.embeddings.sparse import SparseVector
from vector_core.embeddings.tokenization import (
    FuzzyCandidateIndex,
    levenshtein_distance,
    levenshtein_similarity,
)
from vector_core.settings import settings


def test_warm_reader_sees_another_process_replace_the_corpus(tmp_path):
    path = tmp_path / "vocab.db"
    with GlobalVocabulary(path, cache_ttl=3600) as reader:
        reader.register_codebase("corpus", [{"alpha", "parser"}])
        assert reader.vectorize_query("parsr").indices
        assert reader.total_docs == 1
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys\n"
                "from pathlib import Path\n"
                "from vector_core.embeddings.global_vocab import GlobalVocabulary\n"
                "with GlobalVocabulary(Path(sys.argv[1])) as writer:\n"
                "    writer.register_codebase_frequencies('corpus', {'beta': 1, 'anchor': 1}, 20)",
                str(path),
            ],
            check=True,
            timeout=120,
        )

        # A warm fuzzy cache must not drop new dimensions from a stored document.
        doc = reader.vectorize_document("alpha beta")
        assert set(reader.get_tokens_by_indices(doc.indices).values()) == {"alpha", "beta"}
        assert reader.total_docs == reader.stats()["total_docs"] == 20
        assert reader.vocab_size == 4
        assert reader.vectorize_query("beta").values == pytest.approx([1 + math.log(21 / 2)])
        assert reader.vectorize_query("parsr").indices == []
        assert reader.vectorize_query("anchro").indices == reader.vectorize_query("anchor").indices


def test_query_batches_and_document_count_share_one_snapshot(tmp_path):
    path = tmp_path / "vocab.db"
    tokens = {str(i) for i in range(1000, 1700)}
    with GlobalVocabulary(path) as reader, GlobalVocabulary(path) as writer:
        writer.register_codebase("corpus", [tokens])
        reads = 0

        def interleave(statement):
            nonlocal reads
            if "FROM vocabulary WHERE token IN" in statement:
                reads += 1
                if reads == 2:
                    writer.register_codebase("corpus", [tokens] * 10)

        conn = reader._get_conn()
        conn.set_trace_callback(interleave)
        query = reader.vectorize_query(" ".join(tokens))
        conn.set_trace_callback(None)
        assert reads == 2 and writer.total_docs == 10
        # Every term occurs in every document, both before and after the commit.
        assert query.values == [1.0] * len(tokens)
        assert not conn.in_transaction


def test_document_uses_length_from_its_token_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "vocab.db"
    with GlobalVocabulary(path) as reader, GlobalVocabulary(path) as writer:
        writer.register_codebase("corpus", [{"alpha"}])
        expected = reader.vectorize_document("alpha beta")
        lookup = reader._lookup

        def interleave(conn, tokens):
            found = lookup(conn, tokens)
            writer.register_codebase("corpus", [{"alpha", "beta"}])
            return found

        monkeypatch.setattr(reader, "_lookup", interleave)
        assert reader.vectorize_document("alpha beta") == expected
        assert writer.average_length == 2


def test_uncommitted_fuzzy_snapshot_is_never_published(tmp_path):
    with GlobalVocabulary(tmp_path / "vocab.db", cache_ttl=3600) as vocab:
        vocab.register_codebase("corpus", [{"parser"}])
        assert vocab.vectorize_query("parsr").indices == [0]
        cached = vocab._fuzzy_index_cache
        conn = vocab._get_conn()
        conn.execute("UPDATE vocabulary SET doc_freq = 0")
        assert vocab.vectorize_query("parsr").indices == []
        assert conn.in_transaction
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            assert pool.submit(vocab.vectorize_query, "parsr").result(timeout=5).indices == [0]
        conn.rollback()
        assert vocab.vectorize_query("parsr").indices == [0]
        assert vocab._fuzzy_index_cache is cached


def test_fuzzy_refresh_pins_maps_and_total_across_external_commit(tmp_path, monkeypatch):
    path = tmp_path / "vocab.db"
    with GlobalVocabulary(path, cache_ttl=3600) as reader, GlobalVocabulary(path) as writer:
        writer.register_codebase("corpus", [{"parser"}])
        total = global_vocab_module._total_documents

        def interleave(conn):
            writer.register_codebase_frequencies("corpus", {"parse": 1}, 9)
            return total(conn)

        with monkeypatch.context() as patch:
            patch.setattr(global_vocab_module, "_total_documents", interleave)
            before = reader.vectorize_query("parsr")
        assert before.indices == [0]
        assert before.values == [5 / 6]
        after = reader.vectorize_query("parsr")
        assert after.indices == [1]
        assert after.values == pytest.approx([(1 + math.log(5)) * 4 / 5])


def test_private_memory_fuzzy_snapshot_observes_its_own_commits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with GlobalVocabulary(Path(":memory:"), cache_ttl=3600) as vocab:
        vocab.register_codebase("corpus", [{"parser"}])
        assert vocab.vectorize_query("parsr").indices == [0]
        conn = vocab._get_conn()
        with conn:
            conn.execute("UPDATE vocabulary SET doc_freq = 0")
        assert vocab.vectorize_query("parsr").indices == []


@pytest.mark.parametrize(
    ("method", "query", "score"), [("_lookup", "parser", 1.0), ("_read_maps", "parsr", 5 / 6)]
)
def test_close_leaves_inflight_vectorization_its_connection(
    tmp_path, monkeypatch, method, query, score
):
    vocab = GlobalVocabulary(tmp_path / "vocab.db")
    vocab.register_codebase("corpus", [{"parser"}])
    started, release = threading.Event(), threading.Event()
    read = getattr(vocab, method)
    connections = []

    def blocked(conn, *args):
        connections.append(conn)
        if method == "_read_maps":
            connections.append(vocab._cache_observer)
        started.set()
        assert release.wait(5)
        return read(conn, *args)

    monkeypatch.setattr(vocab, method, blocked)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        result = pool.submit(vocab.vectorize_query, query)
        try:
            assert started.wait(5)
            vocab.close()
        finally:
            release.set()
        assert result.result(timeout=5).values == [score]
    assert not vocab._all_conns
    for conn in connections:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")
    with GlobalVocabulary(vocab.db_path) as writer:
        writer.unregister_codebase("corpus")
    with vocab:
        assert vocab.vectorize_query("parsr").indices == []


class TestGlobalVocabularyInit:
    """Tests for GlobalVocabulary initialization."""

    def test_creates_db_file(self, tmp_path):
        """GlobalVocabulary creates database file."""
        db_path = tmp_path / "test_vocab.db"
        vocab = GlobalVocabulary(db_path=db_path)

        assert db_path.exists()
        vocab.close()

    def test_default_settings(self):
        """Default settings are applied."""
        with tempfile.TemporaryDirectory() as tmp:
            vocab = GlobalVocabulary(db_path=Path(tmp) / "test.db")

            assert vocab.min_token_length == 2
            assert len(vocab.stop_tokens) > 0
            assert "the" in vocab.stop_tokens
            vocab.close()

    def test_custom_settings(self):
        """Custom settings are respected."""
        with tempfile.TemporaryDirectory() as tmp:
            vocab = GlobalVocabulary(
                db_path=Path(tmp) / "test.db",
                min_token_length=4,
                stop_tokens={"custom", "stop"},
            )

            assert vocab.min_token_length == 4
            assert vocab.stop_tokens == {"custom", "stop"}
            vocab.close()

    def test_custom_sqlite_synchronous_mode(self, tmp_path):
        """External intent journals can request power-loss durable commits."""
        vocab = GlobalVocabulary(
            db_path=tmp_path / "test.db",
            synchronous="FULL",
        )

        mode = vocab._get_conn().execute("PRAGMA synchronous").fetchone()[0]

        assert mode == 2
        vocab.close()

    def test_empty_vocab_stats(self, tmp_path):
        """Empty vocabulary has correct stats."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        assert vocab.vocab_size == 0
        assert vocab.total_docs == 0
        vocab.close()


class TestTokenization:
    """Tests for tokenization (mirrors SparseVectorizer tests)."""

    def test_camel_case_split(self, tmp_path):
        """CamelCase identifiers are split."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        tokens = vocab.tokenize("getUserData")

        assert "get" in tokens
        assert "user" in tokens
        assert "data" in tokens
        vocab.close()

    def test_snake_case_split(self, tmp_path):
        """snake_case identifiers are split."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        tokens = vocab.tokenize("get_user_data")

        assert "get" in tokens
        assert "user" in tokens
        assert "data" in tokens
        vocab.close()

    def test_stop_token_removal(self, tmp_path):
        """Stop words are removed."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        tokens = vocab.tokenize("the a is for with")

        assert "the" not in tokens
        assert "for" not in tokens
        vocab.close()

    def test_min_length_filter(self, tmp_path):
        """Short tokens are filtered."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db", min_token_length=3)
        tokens = vocab.tokenize("a ab abc abcd")

        assert "a" not in tokens
        assert "ab" not in tokens
        assert "abc" in tokens
        assert "abcd" in tokens
        vocab.close()


class TestCodebaseRegistration:
    """Tests for codebase registration."""

    def test_register_codebase(self, tmp_path):
        """register_codebase adds tokens to vocabulary."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        tokens_per_doc = [
            {"hello", "world"},
            {"foo", "bar"},
        ]
        new_tokens = vocab.register_codebase("test_codebase", tokens_per_doc)

        assert new_tokens == 4
        assert vocab.vocab_size == 4
        assert vocab.total_docs == 2
        vocab.close()

    def test_token_recovery_rejects_unknown_index(self, tmp_path):
        """Recovery never returns a partial mapping for a corrupt sparse vector."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"known"}])

        with pytest.raises(KeyError, match=r"unknown vocabulary indices: \[99\]"):
            vocab.get_tokens_by_indices([0, 99])
        vocab.close()

    def test_token_recovery_returns_every_requested_index(self, tmp_path):
        """Recovery returns a complete mapping in requested-index order."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"alpha", "beta", "gamma"}])
        token_to_index = vocab._get_vocab()
        requested = list(reversed(token_to_index.values()))

        assert vocab.get_tokens_by_indices(requested) == {
            index: token for token, index in reversed(token_to_index.items())
        }
        vocab.close()

    def test_registered_tokens_come_from_the_sparse_vector_if_it_is_usable(self, tmp_path):
        """A document of an earlier release may have been split differently."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        text = "getUser RTX3090"
        old, new = {"get", "user", "rt"}, set(vocab.tokenize(text))
        assert old != new
        vocab.register_codebase("test", [old, {"unrelated"}])
        indices = [vocab._get_vocab()[token] for token in old]

        assert vocab.registered_tokens(text, indices) == old
        assert vocab.registered_tokens(text, []) == set()
        assert vocab.registered_tokens(text, None) == new
        assert vocab.registered_tokens(text, [*indices, 99]) == new
        vocab.close()

    @pytest.mark.parametrize("token", ["unrelated", "ser", "use", "tx", "x3090"])
    def test_vector_of_another_vocabulary_is_told_by_its_words(self, tmp_path, token):
        """None of these was ever a token of the text, although most are within it."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        text = "getUser RTX3090"
        vocab.register_codebase("test", [{"get", "user", token}])
        indices = list(vocab._get_vocab().values())
        assert vocab.vector_tokens(text, indices) is None
        assert vocab.registered_tokens(text, indices) == set(vocab.tokenize(text))
        assert vocab.vector_tokens("", indices) == {"get", "user", token}  # The text is not known.
        vocab.close()

    def test_codebase_ids_include_contribution_without_count(self, tmp_path):
        """Repair tooling can discover historical contribution-only rows."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("stranded", [{"token"}])
        conn = vocab._get_conn()
        conn.execute("DELETE FROM codebase_doc_counts WHERE codebase_id = 'stranded'")
        conn.commit()

        assert "stranded" in vocab.get_codebase_ids()
        vocab.close()

    def test_rebuild_aggregate_frequencies_preserves_indices(self, tmp_path):
        """Unattributed global residue is removed without renumbering tokens."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("one", [{"shared", "first"}])
        vocab.register_codebase("two", [{"shared", "second"}, {"second"}])
        indices_before = vocab._get_vocab().copy()
        conn = vocab._get_conn()
        conn.execute("UPDATE vocabulary SET doc_freq = doc_freq + 100")
        conn.commit()

        vocab.rebuild_aggregate_doc_frequencies()

        assert vocab._get_vocab() == indices_before
        assert vocab._get_doc_freq()["shared"] == 2
        assert vocab._get_doc_freq()["first"] == 1
        assert vocab._get_doc_freq()["second"] == 2
        vocab.close()

    def test_preaggregated_registration_matches_document_registration(self, tmp_path):
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        vocab.register_codebase_frequencies(
            "test",
            {"alpha": 2, "beta": 1},
            2,
        )

        assert vocab.get_codebase_doc_count("test") == 2
        assert vocab._get_doc_freq()["alpha"] == 2
        assert vocab._get_doc_freq()["beta"] == 1
        vocab.close()

    def test_preaggregated_registration_rejects_impossible_frequency(self, tmp_path):
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        with pytest.raises(ValueError, match="no greater than doc_count"):
            vocab.register_codebase_frequencies("test", {"alpha": 2}, 1)

        assert vocab.get_codebase_ids() == []
        vocab.close()

    @pytest.mark.parametrize(
        ("frequencies", "doc_count"),
        [
            ({"alpha": 0.5}, 1),
            ({"alpha": True}, 1),
            ({"alpha": 1}, 1.5),
            ({"alpha": 1}, True),
            ({1: 1}, 1),
            ({"": 1}, 1),
            ({"alpha": 1}, 2**100),
            ({"alpha": 2**100}, 2**100),
        ],
    )
    def test_preaggregated_registration_rejects_invalid_runtime_types(
        self, tmp_path, frequencies, doc_count
    ):
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        with pytest.raises(ValueError):
            vocab.register_codebase_frequencies("test", frequencies, doc_count)

        assert vocab.get_codebase_ids() == []
        assert vocab._get_conn().in_transaction is False
        vocab.close()

    def test_aggregate_rebuild_never_drops_same_named_main_table(self, tmp_path):
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        conn = vocab._get_conn()
        conn.execute("CREATE TABLE aggregate_doc_freq (sentinel TEXT)")
        conn.execute("INSERT INTO aggregate_doc_freq VALUES ('keep')")
        conn.commit()

        vocab.rebuild_aggregate_doc_frequencies()

        assert conn.execute("SELECT sentinel FROM aggregate_doc_freq").fetchone() == ("keep",)
        vocab.close()

    def test_public_invalidation_refreshes_cross_process_snapshot(self, tmp_path):
        """A coordinated reader can discard maps cached before another writer."""
        db_path = tmp_path / "test.db"
        reader = GlobalVocabulary(db_path=db_path, cache_ttl=3600)
        writer = GlobalVocabulary(db_path=db_path, cache_ttl=3600)
        reader.register_codebase("initial", [{"first"}])
        assert "second" not in reader._get_vocab()
        writer.register_codebase("later", [{"second"}])
        assert "second" not in reader._get_vocab()

        reader.invalidate_cache()

        assert "second" in reader._get_vocab()
        reader.close()
        writer.close()

    @pytest.mark.parametrize("kind", ["vocab", "frequencies", "fuzzy"])
    def test_invalidation_cannot_be_overwritten_by_inflight_read(self, tmp_path, monkeypatch, kind):
        """A read started before invalidation cannot publish after it."""
        db_path = tmp_path / f"{kind}.db"
        reader = GlobalVocabulary(db_path=db_path, cache_ttl=3600)
        writer = GlobalVocabulary(db_path=db_path, cache_ttl=3600)
        writer.register_codebase("initial", [{"alpha"}])
        reader.invalidate_cache()
        read_maps = reader._read_maps
        fetched = threading.Event()
        release = threading.Event()
        invalidated = threading.Event()

        def blocking_read(conn):
            snapshot = read_maps(conn)
            if not fetched.is_set():
                fetched.set()
                release.wait(timeout=5.0)
            return snapshot

        monkeypatch.setattr(reader, "_read_maps", blocking_read)

        def read_value():
            if kind == "vocab":
                return reader._get_vocab()
            if kind == "frequencies":
                return reader._get_doc_freq()
            return reader.vectorize_query("alpah")

        read_thread = threading.Thread(target=read_value)
        read_thread.start()
        assert fetched.wait(1.0)
        writer.register_codebase("later", [{"beta"}])

        def invalidate():
            reader.invalidate_cache()
            invalidated.set()

        invalidate_thread = threading.Thread(target=invalidate)
        invalidate_thread.start()
        assert not invalidated.wait(0.05)
        release.set()
        read_thread.join(timeout=1.0)
        invalidate_thread.join(timeout=1.0)
        assert not read_thread.is_alive()
        assert not invalidate_thread.is_alive()

        vocab, frequencies, total = reader._snapshot()
        assert "beta" in vocab
        assert frequencies["beta"] == 1
        assert total == 2
        reader.close()
        writer.close()

    def test_register_multiple_codebases(self, tmp_path):
        """Multiple codebases share vocabulary."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        vocab.register_codebase("codebase1", [{"hello", "world"}])
        vocab.register_codebase("codebase2", [{"hello", "foo"}])

        # "hello" appears in both, should have index once
        assert vocab.vocab_size == 3  # hello, world, foo
        assert vocab.total_docs == 2
        vocab.close()

    def test_unregister_codebase(self, tmp_path):
        """unregister_codebase removes contribution."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        vocab.register_codebase("codebase1", [{"hello", "world"}])
        vocab.register_codebase("codebase2", [{"foo", "bar"}])

        assert vocab.total_docs == 2

        vocab.unregister_codebase("codebase1")

        # Vocabulary tokens remain (append-only)
        assert vocab.vocab_size == 4
        # But doc count decreases
        assert vocab.total_docs == 1
        vocab.close()

    def test_reregister_codebase(self, tmp_path):
        """Re-registering a codebase replaces old contribution."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        vocab.register_codebase("codebase1", [{"hello", "world"}, {"foo"}])
        assert vocab.total_docs == 2

        # Re-register with different docs
        vocab.register_codebase("codebase1", [{"hello"}])
        assert vocab.total_docs == 1  # Old docs replaced
        vocab.close()

    def test_get_codebase_ids(self, tmp_path):
        """get_codebase_ids returns registered codebases."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        vocab.register_codebase("codebase1", [{"hello"}])
        vocab.register_codebase("codebase2", [{"world"}])

        ids = vocab.get_codebase_ids()
        assert set(ids) == {"codebase1", "codebase2"}
        vocab.close()

    def test_get_codebase_stats(self, tmp_path):
        """get_codebase_stats returns codebase info."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        vocab.register_codebase("codebase1", [{"hello", "world"}, {"foo"}])

        stats = vocab.get_codebase_stats("codebase1")
        assert stats is not None
        assert stats["doc_count"] == 2
        assert stats["token_count"] == 3
        vocab.close()


class TestDocumentVectorization:
    """Tests for TF-only document vectors."""

    def test_vectorize_document(self, tmp_path):
        """vectorize_document creates TF-only sparse vector."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"hello", "world", "python"}])

        vec = vocab.vectorize_document("hello hello world")

        assert isinstance(vec, SparseVector)
        assert len(vec.indices) == 2  # hello, world
        assert len(vec.values) == 2
        vocab.close()

    def test_vectorize_document_tf_weights(self, tmp_path):
        """Document vectors use TF weights (not IDF)."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase(
            "test",
            [
                {"hello"},  # hello in 1 doc
                {"rare"},  # rare in 1 doc
            ],
        )

        # Both terms appear once, should have similar TF weights
        vec_hello = vocab.vectorize_document("hello hello hello")
        vec_rare = vocab.vectorize_document("rare rare rare")

        # TF weights for same frequency should be same (log(3) + 1)
        # Regardless of IDF differences
        assert len(vec_hello.values) == 1
        assert len(vec_rare.values) == 1
        assert abs(vec_hello.values[0] - vec_rare.values[0]) < 0.001
        vocab.close()

    def test_vectorize_document_unknown_tokens(self, tmp_path):
        """Unknown tokens are ignored."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"hello"}])

        vec = vocab.vectorize_document("hello unknown words here")

        # Only "hello" should be vectorized
        assert len(vec.indices) == 1
        vocab.close()

    def test_vectorize_empty_document(self, tmp_path):
        """Empty document produces empty vector."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"hello"}])

        vec = vocab.vectorize_document("")

        assert len(vec.indices) == 0
        vocab.close()

    def test_vectorize_document_sorted_indices(self, tmp_path):
        """Document vector indices are sorted."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"alpha", "beta", "gamma", "delta"}])

        vec = vocab.vectorize_document("gamma alpha delta beta")

        # Indices should be sorted ascending
        assert vec.indices == sorted(vec.indices)
        vocab.close()


class TestQueryVectorization:
    """Tests for IDF-only query vectors."""

    def test_vectorize_query(self, tmp_path):
        """vectorize_query creates IDF-only sparse vector."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"hello", "world"}])

        vec = vocab.vectorize_query("hello world")

        assert isinstance(vec, SparseVector)
        assert len(vec.indices) == 2
        vocab.close()

    def test_vectorize_query_idf_weights(self, tmp_path):
        """Query vectors use IDF weights."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase(
            "test",
            [
                {"common", "rare"},
                {"common"},
                {"common"},
            ],
        )

        vec = vocab.vectorize_query("common rare")

        # Find which index is which
        v = vocab._get_vocab()
        common_idx = v.get("common")
        rare_idx = v.get("rare")

        common_weight = None
        rare_weight = None
        for idx, val in zip(vec.indices, vec.values, strict=True):
            if idx == common_idx:
                common_weight = val
            elif idx == rare_idx:
                rare_weight = val

        # Rare term should have higher IDF weight
        assert rare_weight is not None
        assert common_weight is not None
        assert rare_weight > common_weight
        vocab.close()

    def test_vectorize_query_fuzzy_matching(self, tmp_path):
        """Query vectorization supports fuzzy matching."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"handleRequest", "processData"}])

        # Typo should fuzzy match
        vec = vocab.vectorize_query("handlRequest", fuzzy=True)

        # Should produce output if fuzzy match succeeds
        # (exact behavior depends on threshold)
        assert isinstance(vec, SparseVector)
        vocab.close()

    def test_vectorize_query_no_fuzzy(self, tmp_path):
        """Query vectorization without fuzzy ignores unknown terms."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"hello"}])

        vec = vocab.vectorize_query("helllo", fuzzy=False)  # typo

        assert len(vec.indices) == 0
        vocab.close()

    def test_vectorize_query_deduplicates(self, tmp_path):
        """Query vectorization deduplicates tokens."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"hello", "world"}])

        vec = vocab.vectorize_query("hello hello hello world world")

        assert len(vec.indices) == 2
        vocab.close()


class TestCrossCodebaseConsistency:
    """Tests for cross-codebase search consistency."""

    def test_same_tokens_same_indices(self, tmp_path):
        """Same tokens get same indices across codebases."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        vocab.register_codebase("codebase1", [{"hello", "world"}])
        vocab.register_codebase("codebase2", [{"hello", "foo"}])

        # Vectorize documents from different codebases
        vec1 = vocab.vectorize_document("hello world")
        vec2 = vocab.vectorize_document("hello foo")

        # Both should have "hello" at the same index
        v = vocab._get_vocab()
        hello_idx = v["hello"]

        assert hello_idx in vec1.indices
        assert hello_idx in vec2.indices
        vocab.close()

    def test_query_scores_comparable(self, tmp_path):
        """Query scores are comparable across codebases."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        # Two codebases with some overlap
        vocab.register_codebase(
            "codebase1",
            [
                {"authenticate", "user", "session"},
                {"validate", "token"},
            ],
        )
        vocab.register_codebase(
            "codebase2",
            [
                {"authenticate", "api", "key"},
                {"authorize", "request"},
            ],
        )

        # Query should use global IDF
        query_vec = vocab.vectorize_query("authenticate user")

        # IDF is computed from global stats (4 total docs)
        # "authenticate" appears in 2 docs, "user" in 1 doc
        assert vocab.total_docs == 4
        assert len(query_vec.indices) == 2
        vocab.close()


class TestIncrementalUpdate:
    """Tests for incremental vocabulary updates."""

    def test_missing_count_does_not_discard_existing_lengths(self, tmp_path, caplog):
        with GlobalVocabulary(tmp_path / "test.db") as vocab:
            vocab.register_codebase("old", [{"alpha", "beta"}])
            conn = vocab._get_conn()
            with conn:
                conn.execute("DELETE FROM codebase_doc_counts")
            vocab.update_codebase_incremental("old", [{"gamma"}], [], 1)
            assert "historical count" in caplog.text
            assert vocab.total_docs == 1  # The missing count cannot be inferred.
            assert vocab.average_length == 3
            vocab.rebuild_aggregate_doc_frequencies()
            assert vocab.average_length == 3

    @pytest.mark.parametrize("token", ["", 42])
    def test_rejects_invalid_tokens_before_changing_frequencies(self, tmp_path, token):
        with GlobalVocabulary(tmp_path / "test.db") as vocab:
            vocab.register_codebase("cb", [{"42"}])
            with pytest.raises(ValueError, match="nonempty strings"):
                vocab.update_codebase_incremental("cb", [{token}], [], 1)
            with pytest.raises(ValueError, match="nonempty strings"):
                vocab.update_codebase_incremental("cb", [], [{token}], -1)
            assert vocab._get_doc_freq() == {"42": 1}
            assert vocab.total_docs == 1

    def test_writes_validate_frequencies_from_batched_lookups(self, tmp_path):
        with GlobalVocabulary(tmp_path / "test.db") as vocab:
            tokens = {str(i) for i in range(1000, 1700)}
            vocab.register_codebase("one", [tokens])
            seen = []
            conn = vocab._get_conn()
            conn.set_trace_callback(seen.append)
            vocab.register_codebase("two", [tokens])
            vocab.update_codebase_incremental("one", [tokens], [], 1)
            conn.set_trace_callback(None)
            reads = [sql for sql in seen if "FROM vocabulary WHERE token" in sql]
            assert len(reads) == 4  # Two batches for each write, no per-token reads.
            assert vocab._get_doc_freq() == dict.fromkeys(tokens, 3)

    @pytest.mark.parametrize("incremental", [False, True])
    def test_writes_still_reject_aggregate_frequency_overflow(self, tmp_path, incremental):
        with GlobalVocabulary(tmp_path / "test.db") as vocab:
            vocab.register_codebase("one", [{"shared"}])
            conn = vocab._get_conn()
            with conn:
                conn.execute("UPDATE vocabulary SET doc_freq = ?", (2**63 - 1,))
            with pytest.raises(OverflowError, match="document frequency"):
                if incremental:
                    vocab.update_codebase_incremental("two", [{"shared"}], [], 1)
                else:
                    vocab.register_codebase("two", [{"shared"}])
            assert not conn.in_transaction
            assert vocab.get_codebase_ids() == ["one"]
            assert vocab._get_doc_freq()["shared"] == 2**63 - 1

    def test_one_edit_does_not_scan_unrelated_contributions(self, tmp_path):
        with GlobalVocabulary(tmp_path / "test.db") as vocab:
            vocab.register_codebase("one", [{str(i) for i in range(4096)}])
            conn = vocab._get_conn()
            # A scan just to clean up zero rows takes over 20,000 VM instructions.
            conn.set_progress_handler(lambda: 1, 2000)
            try:
                vocab.update_codebase_incremental("one", [{"fresh"}], [{"42"}], 0)
            finally:
                conn.set_progress_handler(None, 0)
            assert vocab._get_doc_freq()["42"] == 0
            assert vocab.get_codebase_stats("one")["token_count"] == 4096

    def test_update_adds_tokens(self, tmp_path):
        """Incremental update adds new tokens."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        vocab.register_codebase("test", [{"hello", "world"}])
        initial_size = vocab.vocab_size

        new_tokens = vocab.update_codebase_incremental(
            "test",
            added_tokens=[{"new", "tokens"}],
            removed_tokens=[],
            net_doc_change=1,
        )

        assert new_tokens == 2
        assert vocab.vocab_size == initial_size + 2
        vocab.close()

    def test_update_establishes_a_missing_doc_count(self, tmp_path):
        """A codebase with no contribution yet must still get its count.

        Regression: the document count was moved with a bare UPDATE, which
        matches no row for a codebase that has never registered. Its tokens
        landed in the vocabulary and in codebase_contributions, but its
        document count stayed absent and therefore read as zero forever. Every
        caller that maintains its contribution purely incrementally, rather
        than seeding it with register_codebase first, was affected, and a
        codebase reporting zero documents while contributing document
        frequencies skews IDF for every codebase sharing the database.
        """
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        vocab.update_codebase_incremental(
            "fresh",
            added_tokens=[{"hello", "world"}],
            removed_tokens=[],
            net_doc_change=1,
        )

        assert vocab.get_codebase_doc_count("fresh") == 1
        assert vocab.total_docs == 1
        vocab.close()

    def test_update_accumulates_from_a_missing_doc_count(self, tmp_path):
        """The count keeps accumulating once the row has been established."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        for token in ("alpha", "beta", "gamma"):
            vocab.update_codebase_incremental(
                "fresh",
                added_tokens=[{token}],
                removed_tokens=[],
                net_doc_change=1,
            )

        assert vocab.get_codebase_doc_count("fresh") == 3
        vocab.close()

    @pytest.mark.parametrize("net_doc_change", [True, 2**63, -(2**63)])
    def test_update_rejects_doc_changes_outside_sqlite_integer(self, tmp_path, net_doc_change):
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        with pytest.raises(ValueError, match="signed SQLite INTEGER"):
            vocab.update_codebase_incremental(
                "fresh",
                added_tokens=[{"hello"}],
                removed_tokens=[],
                net_doc_change=net_doc_change,
            )

        assert vocab.vocab_size == 0
        assert vocab.get_codebase_doc_count("fresh") == 0
        vocab.close()

    def test_update_rolls_back_non_sqlite_exception(self, tmp_path, monkeypatch):
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        with monkeypatch.context() as scoped:
            scoped.setattr(
                vocab,
                "_contribution_deltas",
                MagicMock(side_effect=RuntimeError("injected")),
            )
            with pytest.raises(RuntimeError, match="injected"):
                vocab.update_codebase_incremental(
                    "fresh",
                    added_tokens=[{"transient"}],
                    removed_tokens=[],
                    net_doc_change=1,
                )

        assert vocab._get_conn().in_transaction is False
        assert vocab.vocab_size == 0
        vocab.update_codebase_incremental(
            "fresh",
            added_tokens=[{"committed"}],
            removed_tokens=[],
            net_doc_change=1,
        )
        assert vocab.vocab_size == 1
        vocab.close()

    def test_update_rejects_cumulative_doc_count_overflow(self, tmp_path):
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase_frequencies("full", {}, 2**63 - 1)

        with pytest.raises(OverflowError, match="document count"):
            vocab.update_codebase_incremental(
                "full",
                added_tokens=[],
                removed_tokens=[],
                net_doc_change=1,
            )

        assert vocab.get_codebase_doc_count("full") == 2**63 - 1
        assert vocab._get_conn().in_transaction is False
        vocab.close()

    def test_registration_rejects_aggregate_doc_count_overflow(self, tmp_path):
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase_frequencies("full", {}, 2**63 - 1)

        with pytest.raises(OverflowError, match="total document count"):
            vocab.register_codebase_frequencies("extra", {}, 1)

        assert vocab.get_codebase_doc_count("full") == 2**63 - 1
        assert vocab.get_codebase_doc_count("extra") == 0
        assert vocab._get_conn().in_transaction is False
        vocab.close()

    def test_update_does_not_create_a_negative_doc_count(self, tmp_path):
        """Removing from a corpus that was never registered leaves it empty.

        A corpus with no contribution has nothing to remove, and a negative
        document count would make total_docs, and therefore every IDF weight
        derived from it, meaningless for every codebase in the database.
        """
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        vocab.update_codebase_incremental(
            "fresh",
            added_tokens=[],
            removed_tokens=[{"hello"}],
            net_doc_change=-1,
        )

        assert vocab.get_codebase_doc_count("fresh") == 0
        assert vocab.total_docs == 0
        vocab.close()

    def test_update_leaves_an_untouched_codebase_alone(self, tmp_path):
        """Establishing one codebase's count must not disturb another's."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("existing", [{"one"}, {"two"}])

        vocab.update_codebase_incremental(
            "fresh",
            added_tokens=[{"three"}],
            removed_tokens=[],
            net_doc_change=1,
        )

        assert vocab.get_codebase_doc_count("existing") == 2
        assert vocab.get_codebase_doc_count("fresh") == 1
        assert vocab.total_docs == 3
        vocab.close()

    def test_over_removal_cannot_drive_doc_freq_negative(self, tmp_path):
        """A document frequency is a count of documents and cannot be negative.

        Query weighting is ``log((total + 1) / (df + 1)) + 1``, so a df of -1
        divides by zero and anything below it takes the log of a negative
        number. Either one raises out of ``vectorize_query``, which is on the
        search path of every codebase sharing the database, so one consumer's
        accounting drift would take searching down for all of them.
        """
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"shared"}])

        vocab.update_codebase_incremental(
            "test",
            added_tokens=[],
            removed_tokens=[{"shared"}, {"shared"}, {"shared"}],
            net_doc_change=-3,
        )

        assert vocab._get_doc_freq()["shared"] == 0
        assert vocab.vectorize_query("shared") is not None
        vocab.close()

    def test_reregistration_cannot_drive_doc_freq_negative(self, tmp_path):
        """The same invariant on the removal half of register_codebase."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("a", [{"shared"}])
        vocab.register_codebase("b", [{"shared"}])

        # Drop b's own contribution out from under the shared counter, then
        # re-register a smaller corpus for a.
        vocab.update_codebase_incremental(
            "a",
            added_tokens=[],
            removed_tokens=[{"shared"}, {"shared"}],
            net_doc_change=-2,
        )
        vocab.register_codebase("b", [])

        assert vocab._get_doc_freq().get("shared", 0) >= 0
        assert vocab.vectorize_query("shared") is not None
        vocab.close()

    def test_over_removal_leaves_another_codebase_share_intact(self, tmp_path):
        """A codebase can only take back what it put in.

        Flooring the aggregate on its own would hide the discrepancy rather
        than prevent it: the over-removal would already have consumed the other
        codebase's share of the shared token before the floor applied.
        """
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("a", [{"shared"}])
        vocab.register_codebase("b", [{"shared"}])
        assert vocab._get_doc_freq()["shared"] == 2

        vocab.update_codebase_incremental(
            "a",
            added_tokens=[],
            removed_tokens=[{"shared"}, {"shared"}, {"shared"}],
            net_doc_change=-3,
        )

        # a contributed one, so only one comes off; b's share survives.
        assert vocab._get_doc_freq()["shared"] == 1
        conn = sqlite3.connect(vocab.db_path)
        try:
            total = conn.execute(
                "SELECT SUM(doc_freq) FROM codebase_contributions WHERE token = 'shared'"
            ).fetchone()[0]
        finally:
            conn.close()
        assert total == 1
        vocab.close()

    def test_a_token_added_and_removed_in_one_call_settles_correctly(self, tmp_path):
        """The contribution settles at max(existing + added - removed, 0).

        Capping the removal alone gets this wrong: with one contribution, one
        addition and two removals, only one removal would be permitted and the
        addition would then leave the row at 1 instead of 0, where the
        zero-count cleanup can no longer reach it.
        """
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("a", [{"shared"}])

        vocab.update_codebase_incremental(
            "a",
            added_tokens=[{"shared"}],
            removed_tokens=[{"shared"}, {"shared"}],
            net_doc_change=-1,
        )

        conn = sqlite3.connect(vocab.db_path)
        try:
            row = conn.execute(
                "SELECT doc_freq FROM codebase_contributions "
                "WHERE codebase_id = 'a' AND token = 'shared'"
            ).fetchone()
        finally:
            conn.close()
        assert row is None, "a settled contribution of zero must be cleaned up"
        assert vocab._get_doc_freq().get("shared", 0) == 0
        vocab.close()

    def test_addition_only_update_reads_no_contributions(self, tmp_path):
        """An addition needs no current contribution, and this runs inside the
        writer transaction, so it must not load the codebase's whole table."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("a", [{"one"}, {"two"}, {"three"}])

        conn = vocab._get_conn()
        seen: list[str] = []
        conn.set_trace_callback(lambda sql: seen.append(" ".join(sql.split())))
        try:
            vocab.update_codebase_incremental(
                "a",
                added_tokens=[{"four"}],
                removed_tokens=[],
                net_doc_change=1,
            )
        finally:
            conn.set_trace_callback(None)

        reads = [s for s in seen if "doc_freq FROM codebase_contributions" in s]
        assert reads == []
        assert vocab.get_codebase_doc_count("a") == 4
        vocab.close()

    def test_unregister_removes_a_count_row_without_contributions(self, tmp_path):
        """An incremental removal can establish a zero row with no tokens.

        Leaving it behind would keep an unregistered codebase visible through
        get_codebase_ids() and counted in stats().
        """
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.update_codebase_incremental(
            "ghost",
            added_tokens=[],
            removed_tokens=[{"hello"}],
            net_doc_change=-1,
        )

        vocab.unregister_codebase("ghost")

        assert "ghost" not in vocab.get_codebase_ids()
        vocab.close()

    def test_update_removes_contribution(self, tmp_path):
        """Incremental update decrements doc_freq."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        vocab.register_codebase(
            "test",
            [
                {"hello", "world"},
                {"hello", "foo"},
            ],
        )

        # Remove a doc with "hello"
        vocab.update_codebase_incremental(
            "test",
            added_tokens=[],
            removed_tokens=[{"hello", "world"}],
            net_doc_change=-1,
        )

        # "hello" doc_freq should decrease
        doc_freq = vocab._get_doc_freq()
        assert doc_freq["hello"] == 1  # Was 2, now 1
        assert doc_freq["world"] == 0  # Was 1, now 0
        vocab.close()


class TestPersistence:
    """Tests for vocabulary persistence across restarts."""

    def test_persist_across_restart(self, tmp_path):
        """Vocabulary persists across GlobalVocabulary instances."""
        db_path = tmp_path / "test.db"

        # Create and populate
        vocab1 = GlobalVocabulary(db_path=db_path)
        vocab1.register_codebase("test", [{"hello", "world", "python"}])
        vocab1.close()

        # Reopen
        vocab2 = GlobalVocabulary(db_path=db_path)

        assert vocab2.vocab_size == 3
        assert vocab2.total_docs == 1
        vocab2.close()

    def test_indices_stable_across_restart(self, tmp_path):
        """Token indices are stable across restarts."""
        db_path = tmp_path / "test.db"

        # Create and get indices
        vocab1 = GlobalVocabulary(db_path=db_path)
        vocab1.register_codebase("test", [{"hello", "world"}])
        indices1 = vocab1._get_vocab().copy()
        vocab1.close()

        # Reopen and check indices
        vocab2 = GlobalVocabulary(db_path=db_path)
        indices2 = vocab2._get_vocab()

        assert indices1 == indices2
        vocab2.close()

    def test_vector_reproducible_after_restart(self, tmp_path):
        """Same text produces same vector after restart."""
        db_path = tmp_path / "test.db"

        # Create and vectorize
        vocab1 = GlobalVocabulary(db_path=db_path)
        vocab1.register_codebase("test", [{"hello", "world", "python"}])
        vec1 = vocab1.vectorize_document("hello world python")
        vocab1.close()

        # Reopen and vectorize again
        vocab2 = GlobalVocabulary(db_path=db_path)
        vec2 = vocab2.vectorize_document("hello world python")

        assert vec1.indices == vec2.indices
        assert vec1.values == vec2.values
        vocab2.close()


class TestThreadSafety:
    """Tests for thread-safe operations."""

    def test_concurrent_get_instance_returns_same_object(self, tmp_path, monkeypatch):
        """Multiple threads calling get_instance() get the same instance.

        Tests that the lock-first singleton pattern prevents race conditions.
        """

        # Reset singleton state first
        GlobalVocabulary.reset_instance()

        # Monkeypatch the cache_dir to use tmp_path
        monkeypatch.setattr(settings, "cache_dir", tmp_path)

        results = []
        errors = []
        barrier = threading.Barrier(10)  # Synchronize thread starts

        def get_instance_thread():
            try:
                barrier.wait()  # All threads start together
                instance = GlobalVocabulary.get_instance()
                results.append(id(instance))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=get_instance_thread) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Cleanup
        GlobalVocabulary.reset_instance()

        assert not errors, f"Errors occurred: {errors}"
        assert len(results) == 10
        # All threads should get the same instance (same id)
        assert len(set(results)) == 1, f"Got different instances: {set(results)}"

    def test_concurrent_register(self, tmp_path):
        """Concurrent codebase registration is safe."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        def register(codebase_id):
            vocab.register_codebase(
                codebase_id,
                [{"token_" + codebase_id}],
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(register, f"codebase_{i}") for i in range(10)]
            concurrent.futures.wait(futures)

        assert vocab.total_docs == 10
        vocab.close()

    def test_concurrent_vectorize(self, tmp_path):
        """Concurrent vectorization is safe."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"hello", "world", "python", "code"}])

        results = []

        def vectorize(text):
            vec = vocab.vectorize_document(text)
            results.append(vec)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            texts = ["hello world", "python code", "hello python", "world code"]
            futures = [executor.submit(vectorize, t) for t in texts]
            concurrent.futures.wait(futures)

        assert len(results) == 4
        assert all(isinstance(r, SparseVector) for r in results)
        vocab.close()


class TestEdgeCases:
    """Tests for edge cases."""

    def test_register_empty_docs(self, tmp_path):
        """Registering with no docs is handled."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        new_tokens = vocab.register_codebase("test", [])

        assert new_tokens == 0
        assert vocab.total_docs == 0
        vocab.close()

    def test_unregister_nonexistent(self, tmp_path):
        """Unregistering nonexistent codebase is safe."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        # Should not raise
        vocab.unregister_codebase("nonexistent")
        vocab.close()

    def test_get_stats_nonexistent_codebase(self, tmp_path):
        """get_codebase_stats returns None for unknown codebase."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        stats = vocab.get_codebase_stats("nonexistent")
        assert stats is None
        vocab.close()

    def test_global_stats(self, tmp_path):
        """stats() returns comprehensive info."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("codebase1", [{"hello"}])
        vocab.register_codebase("codebase2", [{"world"}])

        stats = vocab.stats()

        assert stats["vocab_size"] == 2
        assert stats["total_docs"] == 2
        assert stats["codebase_count"] == 2
        vocab.close()

    def test_context_manager(self, tmp_path):
        """GlobalVocabulary works as context manager."""
        db_path = tmp_path / "test.db"

        with GlobalVocabulary(db_path=db_path) as vocab:
            vocab.register_codebase("test", [{"hello"}])
            assert vocab.vocab_size == 1

    def test_append_only_vocabulary(self, tmp_path):
        """Vocabulary indices are append-only."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        # Register first codebase
        vocab.register_codebase("cb1", [{"hello", "world"}])
        initial_vocab = vocab._get_vocab().copy()

        # Unregister it
        vocab.unregister_codebase("cb1")

        # Indices should remain (append-only)
        post_unregister_vocab = vocab._get_vocab()
        assert initial_vocab == post_unregister_vocab

        # Register new codebase - should get new indices, not reuse
        vocab.register_codebase("cb2", [{"foo", "bar"}])
        final_vocab = vocab._get_vocab()

        # All original indices preserved, new ones added
        for token, idx in initial_vocab.items():
            assert final_vocab[token] == idx

        # New tokens have higher indices
        max_old_idx = max(initial_vocab.values())
        for token in ["foo", "bar"]:
            assert final_vocab[token] > max_old_idx
        vocab.close()

    def test_fuzzy_match_empty_vocab(self, tmp_path):
        """Fuzzy matching with empty vocab returns None."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        match, sim = vocab._find_fuzzy_match("test", {}, {}, 0.75)

        assert match is None
        assert sim == 0.0
        vocab.close()

    def test_schema_version_set_on_new_db(self, tmp_path):
        """Schema version is set when creating new database."""

        db_path = tmp_path / "test.db"
        vocab = GlobalVocabulary(db_path=db_path)
        vocab.close()

        # Verify schema version is set
        conn = sqlite3.connect(str(db_path))
        cursor = conn.execute("SELECT value FROM metadata WHERE key = 'schema_version'")
        row = cursor.fetchone()
        conn.close()

        assert row is not None
        assert int(row[0]) == SCHEMA_VERSION

    def test_schema_version_future_version_raises(self, tmp_path):
        """Opening database with newer schema version raises error."""

        db_path = tmp_path / "test.db"

        # Create database with future schema version
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)
        conn.execute(
            "INSERT INTO metadata VALUES ('schema_version', ?)", (str(SCHEMA_VERSION + 1),)
        )
        conn.commit()
        conn.close()

        # Attempting to open should raise
        with pytest.raises(ValueError, match="newer than supported"):
            GlobalVocabulary(db_path=db_path)


class TestLevenshteinDistance:
    """Tests for Levenshtein distance/similarity functions."""

    def test_distance_identical_strings(self):
        """Identical strings have distance 0."""
        assert levenshtein_distance("hello", "hello") == 0

    def test_distance_empty_second_string(self):
        """Distance to empty string equals first string length."""
        assert levenshtein_distance("hello", "") == 5

    def test_distance_empty_first_string(self):
        """Distance from empty string equals second string length."""
        assert levenshtein_distance("", "world") == 5

    def test_distance_single_substitution(self):
        """Single character difference has distance 1."""
        assert levenshtein_distance("cat", "bat") == 1

    def test_distance_single_insertion(self):
        """Single insertion has distance 1."""
        assert levenshtein_distance("cat", "cats") == 1

    def test_distance_single_deletion(self):
        """Single deletion has distance 1."""
        assert levenshtein_distance("cats", "cat") == 1

    def test_distance_swap_for_shorter_first(self):
        """Handles case where s1 is shorter than s2 (internal swap)."""
        # This exercises the len(s1) < len(s2) branch
        assert levenshtein_distance("ab", "abcdef") == 4

    def test_similarity_identical_strings(self):
        """Identical strings have similarity 1.0."""
        assert levenshtein_similarity("hello", "hello") == 1.0

    def test_similarity_empty_first_string(self):
        """Empty first string returns 0.0."""
        assert levenshtein_similarity("", "hello") == 0.0

    def test_similarity_empty_second_string(self):
        """Empty second string returns 0.0."""
        assert levenshtein_similarity("hello", "") == 0.0

    def test_similarity_both_empty(self):
        """Both empty strings returns 0.0."""
        assert levenshtein_similarity("", "") == 0.0

    def test_similarity_similar_words(self):
        """Similar words have high similarity."""
        sim = levenshtein_similarity("kitten", "sitting")
        # kitten -> sitting: 3 edits (k->s, e->i, +g)
        # max_len = 7, distance = 3, similarity = 1 - 3/7 ≈ 0.57
        assert 0.5 < sim < 0.6

    def test_similarity_completely_different(self):
        """Completely different words have low similarity."""
        sim = levenshtein_similarity("abc", "xyz")
        # abc -> xyz: 3 edits
        # max_len = 3, distance = 3, similarity = 0
        assert sim == 0.0

    def test_distance_matches_reference_dp_on_random_strings(self):
        """levenshtein_distance equals a dynamic-programming reference."""
        rng = random.Random(20261101)
        for _ in range(3000):
            s1 = _random_word(rng, 0, 14)
            s2 = _mutate(rng, s1) if rng.random() < 0.5 else _random_word(rng, 0, 14)
            assert levenshtein_distance(s1, s2) == _reference_levenshtein(s1, s2), (s1, s2)

    def test_similarity_matches_reference_on_random_strings(self):
        """levenshtein_similarity returns the reference's exact float, 0.0 for empty input."""
        rng = random.Random(20261102)
        for _ in range(3000):
            s1 = _random_word(rng, 0, 14)
            s2 = _mutate(rng, s1) if rng.random() < 0.5 else _random_word(rng, 0, 14)
            assert levenshtein_similarity(s1, s2) == _reference_similarity(s1, s2), (s1, s2)


class TestContextManagerAndCleanup:
    """Tests for context manager and cleanup (lines 780-791)."""

    def test_context_manager_usage(self, tmp_path):
        """GlobalVocabulary can be used as context manager."""
        with GlobalVocabulary(db_path=tmp_path / "test.db") as vocab:
            vocab.register_codebase("test", [{"token"}])
            assert vocab.vocab_size > 0

    def test_del_handles_exception_silently(self, tmp_path, monkeypatch):
        """__del__ silently handles exceptions (lines 780-783)."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        # Force close to raise an exception
        def raise_error():
            raise RuntimeError("Simulated shutdown error")

        monkeypatch.setattr(vocab, "close", raise_error)

        # __del__ should not raise even when close() raises
        vocab.__del__()  # Should not raise

    def test_del_with_no_connection(self, tmp_path):
        """__del__ handles case when no connection exists."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.close()
        vocab.__del__()  # Should handle already-closed state


class TestExceptionRollback:
    """Tests for database transaction rollback on exceptions."""

    def test_unregister_binding_error_releases_writer(self, tmp_path):
        with GlobalVocabulary(tmp_path / "test.db") as vocab:
            with pytest.raises(UnicodeEncodeError):
                vocab.unregister_codebase("\udc00")
            assert not vocab._get_conn().in_transaction
            vocab.register_codebase("valid", [{"word"}])

    def test_rebuild_rolls_back_python_error(self, tmp_path, monkeypatch):
        with GlobalVocabulary(tmp_path / "test.db") as vocab:
            vocab.register_codebase("one", [{"token"}])
            conn = vocab._get_conn()
            with conn:
                conn.execute("UPDATE vocabulary SET doc_freq = 42")
            monkeypatch.setattr(vocab, "_fill_lengths", MagicMock(side_effect=RuntimeError))
            with pytest.raises(RuntimeError):
                vocab.rebuild_aggregate_doc_frequencies()
            assert not conn.in_transaction
            assert vocab._get_doc_freq()["token"] == 42

    def test_register_codebase_handles_exception(self, tmp_path):
        """register_codebase propagates exceptions (tests exception path)."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        # This should work normally
        vocab.register_codebase("good", [{"token1"}])
        assert vocab.vocab_size > 0
        vocab.close()

    def test_unregister_nonexistent_codebase(self, tmp_path):
        """unregister_codebase handles nonexistent codebase gracefully."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        # Unregistering a codebase that doesn't exist should not fail
        vocab.unregister_codebase("nonexistent")

        vocab.close()

    def test_update_incremental_works(self, tmp_path):
        """update_codebase_incremental works correctly."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        # First register
        vocab.register_codebase("test", [{"token1"}])

        # Incremental update
        new_tokens = vocab.update_codebase_incremental(
            "test", added_tokens=[{"newtok1", "newtok2"}], removed_tokens=[], net_doc_change=1
        )

        assert new_tokens >= 0
        vocab.close()


class TestCodebaseDocCount:
    """Tests for get_codebase_doc_count edge cases."""

    def test_nonexistent_codebase_returns_zero(self, tmp_path):
        """get_codebase_doc_count returns 0 for nonexistent codebase (line 267)."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        count = vocab.get_codebase_doc_count("nonexistent_codebase")

        assert count == 0
        vocab.close()

    def test_existing_codebase_returns_count(self, tmp_path):
        """get_codebase_doc_count returns correct count."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("mybase", [{"token1"}, {"token2"}, {"token3"}])

        count = vocab.get_codebase_doc_count("mybase")

        assert count == 3
        vocab.close()


class TestFuzzyMatching:
    """Tests for fuzzy token matching (lines 716-719)."""

    def test_find_fuzzy_match_exact_match(self, tmp_path):
        """Exact match returns perfect score."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"hello", "world"}])

        # Get vocabulary dict for testing private method
        vocab_dict = vocab._get_vocab()
        match, score = vocab._find_fuzzy_match("hello", vocab_dict, vocab._get_doc_freq())

        assert match == "hello"
        assert score == 1.0
        vocab.close()

    def test_find_fuzzy_match_similar_token(self, tmp_path):
        """Fuzzy match finds similar tokens (lines 716-719)."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"hello", "hallo", "world"}])

        vocab_dict = vocab._get_vocab()
        match, score = vocab._find_fuzzy_match(
            "hxllo", vocab_dict, vocab._get_doc_freq(), threshold=0.6
        )

        # "hxllo" is close to both "hello" and "hallo"
        assert match in ["hello", "hallo"]
        assert score >= 0.6
        vocab.close()

    def test_find_fuzzy_match_no_match_below_threshold(self, tmp_path):
        """No match returns None when below threshold."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        vocab.register_codebase("test", [{"abcdefgh"}])

        vocab_dict = vocab._get_vocab()
        match, score = vocab._find_fuzzy_match(
            "xyz", vocab_dict, vocab._get_doc_freq(), threshold=0.8
        )

        assert match is None
        assert score == 0.0
        vocab.close()

    def test_find_fuzzy_match_empty_vocab(self, tmp_path):
        """Empty vocabulary returns None."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")

        match, score = vocab._find_fuzzy_match("anything", {}, {})

        assert match is None
        assert score == 0.0
        vocab.close()

    def test_find_fuzzy_match_length_filtering(self, tmp_path):
        """Only tokens of similar length are considered."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        # Add tokens of varying lengths
        vocab.register_codebase("test", [{"ab", "abc", "abcd", "abcdefghij", "abcdefghijklmnop"}])

        vocab_dict = vocab._get_vocab()
        # Looking for 4-char token, should only match similar lengths
        match, score = vocab._find_fuzzy_match(
            "abce", vocab_dict, vocab._get_doc_freq(), threshold=0.5
        )

        # Should match "abcd" (length 4), not the very long or very short ones
        if match is not None:
            assert abs(len(match) - 4) <= 2
        vocab.close()

    def test_find_fuzzy_match_iterates_candidates(self, tmp_path):
        """Tests the for loop iteration over candidates (lines 715-719)."""
        vocab = GlobalVocabulary(db_path=tmp_path / "test.db")
        # Register multiple similar tokens
        vocab.register_codebase("test", [{"test", "tests", "tested", "testing"}])

        vocab_dict = vocab._get_vocab()
        # Find best match among similar tokens
        match, score = vocab._find_fuzzy_match(
            "testy", vocab_dict, vocab._get_doc_freq(), threshold=0.6
        )

        # Should find one of the similar tokens
        assert match is not None
        assert score > 0.6
        vocab.close()


class TestFuzzyMatchCandidateOrdering:
    """_find_fuzzy_match must score every length-window token, so the closest
    match is found even amid many unrelated same-length tokens. A fixed
    candidate cap could crowd out an insertion/deletion typo (whose length
    differs by one) with same-length decoys."""

    def test_insertion_typo_not_crowded_out_by_same_length_tokens(self, tmp_path):
        vocab_obj = GlobalVocabulary(db_path=tmp_path / "fz.db")
        # 600 unrelated length-6 decoys (more than the old 500-candidate cap),
        # then the true match "hello" (length 5, one deletion from "helllo").
        vocab = {f"qqq{i:03d}": i for i in range(600)}
        vocab["hello"] = 600
        doc_freq = dict.fromkeys(vocab, 1)
        match, sim = vocab_obj._find_fuzzy_match("helllo", vocab, doc_freq, 0.7)
        assert match == "hello"
        assert sim >= 0.7


# Reference implementation of fuzzy matching: a plain dynamic-programming edit
# distance, the rules for which words may match, and a scan over every vocabulary
# token with doc_freq > 0.


def _reference_levenshtein(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if len(s2) == 0:
        return len(s1)
    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def _reference_similarity(s1: str, s2: str) -> float:
    if not s1 or not s2:
        return 0.0
    return 1.0 - (_reference_levenshtein(s1, s2) / max(len(s1), len(s2)))


def _reference_osa(s1: str, s2: str) -> int:
    """Edit distance in which swapping two adjacent characters is one edit."""
    rows = [[max(i, j) if not i * j else 0 for j in range(len(s2) + 1)] for i in range(len(s1) + 1)]
    for i in range(1, len(s1) + 1):
        for j in range(1, len(s2) + 1):
            rows[i][j] = min(
                rows[i - 1][j] + 1,
                rows[i][j - 1] + 1,
                rows[i - 1][j - 1] + (s1[i - 1] != s2[j - 1]),
            )
            if i > 1 and j > 1 and s1[i - 1] == s2[j - 2] and s1[i - 2] == s2[j - 1]:
                rows[i][j] = min(rows[i][j], rows[i - 2][j - 2] + 1)
    return rows[-1][-1]


def _reference_score(token: str, candidate: str) -> float:
    """Similarity if the pair may match at all, else 0.0."""
    shorter = min(len(token), len(candidate))
    if shorter < 5 or not token.isalpha() or not candidate.isalpha():
        return 0.0
    distance = _reference_osa(token, candidate)
    if distance > (1 if shorter < 9 else 2):
        return 0.0
    return 1.0 - distance / max(len(token), len(candidate))


def _reference_fuzzy_match(
    token: str, vocab: dict[str, int], doc_freq: dict[str, int], threshold: float
) -> tuple[str | None, float]:
    best_match = None
    best_score = 0.0
    for candidate in vocab:
        if doc_freq.get(candidate, 0) <= 0:
            continue
        if abs(len(candidate) - len(token)) > 2:
            continue
        score = _reference_score(token, candidate)
        if score > best_score and score >= threshold:
            best_score = score
            best_match = candidate
    return best_match, best_score


# A small alphabet makes near-duplicates and equal scores common; its non-ASCII
# characters (two-byte, CJK, astral) check that matching works on code points.
_FUZZ_ALPHABET = "é字𝐚"


def _random_word(rng: random.Random, min_len: int = 3, max_len: int = 12) -> str:
    return "".join(rng.choice(_FUZZ_ALPHABET) for _ in range(rng.randint(min_len, max_len)))


def _mutate(rng: random.Random, word: str) -> str:
    """Apply one to three random edits, including swaps of adjacent characters."""
    chars = list(word)
    for _ in range(rng.randint(1, 3)):
        op = rng.choice(("insert", "delete", "substitute", "swap"))
        if op == "insert" or not chars:
            chars.insert(rng.randint(0, len(chars)), rng.choice(_FUZZ_ALPHABET))
        elif op == "swap":
            i = rng.randrange(len(chars))
            chars[i : i + 2] = reversed(chars[i : i + 2])
        elif op == "delete":
            del chars[rng.randrange(len(chars))]
        else:
            chars[rng.randrange(len(chars))] = rng.choice(_FUZZ_ALPHABET)
    return "".join(chars)


def _random_vocabulary(rng: random.Random, size: int) -> tuple[dict[str, int], dict[str, int]]:
    """Vocabulary in generation order, about a third of it with doc_freq 0."""
    vocab: dict[str, int] = {}
    while len(vocab) < size:
        if vocab and rng.random() < 0.6:
            word = _mutate(rng, rng.choice(list(vocab)))
        else:
            word = _random_word(rng)
        if word and word not in vocab:
            vocab[word] = len(vocab)
    doc_freq = {token: 0 if rng.random() < 0.35 else rng.randint(1, 5) for token in vocab}
    return vocab, doc_freq


def _random_query_token(rng: random.Random, vocab: dict[str, int]) -> str:
    roll = rng.random()
    if roll < 0.6:
        return _mutate(rng, rng.choice(list(vocab)))
    if roll < 0.75:
        return rng.choice(list(vocab))
    if roll < 0.98:
        return _random_word(rng)
    return ""


_THRESHOLDS = (0.0, 0.3, 0.5, 0.6, 2 / 3, 0.7, 0.75, 0.8, 0.875, 0.9, 1.0)


class _CoverageCounts:
    """How often generated cases hit the situations the differential test targets."""

    def __init__(self) -> None:
        self.matches = 0
        self.ties = 0
        self.cross_length_ties = 0
        self.closer_zero_frequency = 0

    def record(
        self,
        token: str,
        vocab: dict[str, int],
        doc_freq: dict[str, int],
        threshold: float,
        expected: tuple[str | None, float],
    ) -> None:
        match, score = expected
        if match is None:
            return
        self.matches += 1
        tied = [
            candidate
            for candidate in vocab
            if doc_freq.get(candidate, 0) > 0
            and abs(len(candidate) - len(token)) <= 2
            and _reference_score(token, candidate) == score
        ]
        if len(tied) > 1:
            self.ties += 1
            if len({len(candidate) for candidate in tied}) > 1:
                self.cross_length_ties += 1
        if any(
            doc_freq.get(candidate, 0) <= 0
            and abs(len(candidate) - len(token)) <= 2
            and _reference_score(token, candidate) > score
            for candidate in vocab
        ):
            self.closer_zero_frequency += 1


class TestFuzzyMatchDifferential:
    """_find_fuzzy_match returns exactly what the reference scan over live
    tokens returns: the same token and the identical similarity float."""

    def test_matches_reference_on_random_vocabularies(self, tmp_path):
        vocab_obj = GlobalVocabulary(db_path=tmp_path / "diff.db")
        rng = random.Random(1101)
        counts = _CoverageCounts()
        for _ in range(40):
            vocab, doc_freq = _random_vocabulary(rng, rng.randint(20, 160))
            for _ in range(60):
                token = _random_query_token(rng, vocab)
                threshold = rng.choice((*_THRESHOLDS, rng.random()))
                expected = _reference_fuzzy_match(token, vocab, doc_freq, threshold)
                actual = vocab_obj._find_fuzzy_match(token, vocab, doc_freq, threshold)
                assert actual == expected, (token, threshold)
                counts.record(token, vocab, doc_freq, threshold, expected)
        vocab_obj.close()

        # The generated cases must exercise ties (including ties between
        # candidates of different lengths) and zero-frequency tokens that would
        # have won, or the comparison above proves little.
        assert counts.matches >= 300
        assert counts.ties >= 50
        assert counts.cross_length_ties >= 20
        assert counts.closer_zero_frequency >= 20

    def test_matches_reference_on_registered_vocabulary(self, tmp_path):
        """Same comparison on snapshots read from SQLite after a codebase is removed."""
        vocab_obj = GlobalVocabulary(db_path=tmp_path / "diff.db")
        rng = random.Random(1102)
        vocab, _ = _random_vocabulary(rng, 400)
        tokens = list(vocab)
        kept = [set(rng.sample(tokens, 40)) for _ in range(10)]
        removed = [set(rng.sample(tokens, 40)) for _ in range(10)]
        vocab_obj.register_codebase("kept", kept)
        vocab_obj.register_codebase("removed", removed)
        vocab_obj.unregister_codebase("removed")

        snapshot = vocab_obj._get_vocab()
        doc_freq = vocab_obj._get_doc_freq()
        assert any(doc_freq[token] == 0 for token in snapshot)
        for _ in range(400):
            token = _random_query_token(rng, snapshot)
            threshold = rng.choice(_THRESHOLDS)
            expected = _reference_fuzzy_match(token, snapshot, doc_freq, threshold)
            assert vocab_obj._find_fuzzy_match(token, snapshot, doc_freq, threshold) == (
                expected
            ), (token, threshold)
        vocab_obj.close()


class TestFuzzyMatchSemantics:
    """Boundary, tie and length-window rules of _find_fuzzy_match."""

    def test_score_equal_to_threshold_matches(self, tmp_path):
        """Distance 2 at length 10 scores exactly 0.8, which meets threshold 0.8."""
        vocab_obj = GlobalVocabulary(db_path=tmp_path / "fz.db")
        vocab = {"abcdefghxy": 0}
        doc_freq = {"abcdefghxy": 1}

        assert vocab_obj._find_fuzzy_match("abcdefghij", vocab, doc_freq, 0.8) == (
            "abcdefghxy",
            0.8,
        )
        assert vocab_obj._find_fuzzy_match("abcdefghij", vocab, doc_freq, 0.8000001) == (None, 0.0)
        vocab_obj.close()

    def test_tie_goes_to_first_token_in_iteration_order(self, tmp_path):
        vocab_obj = GlobalVocabulary(db_path=tmp_path / "fz.db")
        forward = {"abcdx": 0, "abcdy": 1}
        backward = {"abcdy": 0, "abcdx": 1}
        doc_freq = {"abcdx": 1, "abcdy": 1}

        assert vocab_obj._find_fuzzy_match("abcdz", forward, doc_freq, 0.7) == ("abcdx", 0.8)
        assert vocab_obj._find_fuzzy_match("abcdz", backward, doc_freq, 0.7) == ("abcdy", 0.8)
        vocab_obj.close()

    def test_tie_between_lengths_goes_to_first_token_in_iteration_order(self, tmp_path):
        """A deletion and a substitution both score 1 - 1/8; order decides, not length."""
        vocab_obj = GlobalVocabulary(db_path=tmp_path / "fz.db")
        doc_freq = {"abcdefgx": 1, "abcdefg": 1}

        longer_first = {"abcdefgx": 0, "abcdefg": 1}
        shorter_first = {"abcdefg": 0, "abcdefgx": 1}

        assert vocab_obj._find_fuzzy_match("abcdefgh", longer_first, doc_freq, 0.75) == (
            "abcdefgx",
            0.875,
        )
        assert vocab_obj._find_fuzzy_match("abcdefgh", shorter_first, doc_freq, 0.75) == (
            "abcdefg",
            0.875,
        )
        vocab_obj.close()

    def test_length_window_excludes_three_character_difference(self, tmp_path):
        """A 3-character length gap is excluded even though its score would pass."""
        vocab_obj = GlobalVocabulary(db_path=tmp_path / "fz.db")
        token = "abcdefghijkl"
        too_short = "abcdefghi"
        assert levenshtein_similarity(token, too_short) == 0.75

        vocab = {too_short: 0}
        assert vocab_obj._find_fuzzy_match(token, vocab, {too_short: 1}, 0.7) == (None, 0.0)

        vocab = {too_short: 0, "abcdefghij": 1}
        doc_freq = {too_short: 1, "abcdefghij": 1}
        match, score = vocab_obj._find_fuzzy_match(token, vocab, doc_freq, 0.7)
        assert match == "abcdefghij"
        assert score == levenshtein_similarity(token, "abcdefghij")
        vocab_obj.close()

    def test_zero_frequency_and_missing_tokens_are_not_candidates(self, tmp_path):
        vocab_obj = GlobalVocabulary(db_path=tmp_path / "fz.db")
        vocab = {"parser": 0, "parses": 1, "parse": 2}
        doc_freq = {"parser": 0, "parse": 1}

        assert vocab_obj._find_fuzzy_match("parsr", vocab, doc_freq, 0.7) == (
            "parse",
            levenshtein_similarity("parsr", "parse"),
        )
        vocab_obj.close()


class TestFuzzyMatchSkipsRemovedTokens:
    """Tokens that no stored document contains are not fuzzy-match targets.

    "parsr" is one edit from both "parser" (similarity 5/6) and "parse"
    (similarity 4/5).
    """

    def test_zero_frequency_token_not_chosen_after_unregister(self, tmp_path):
        vocab = GlobalVocabulary(db_path=tmp_path / "fz.db")
        vocab.register_codebase("live", [{"parse", "other"}])
        vocab.register_codebase("gone", [{"parser"}])
        indices = vocab._get_vocab()

        before = vocab.vectorize_query("parsr", fuzzy_threshold=0.7)
        assert before.indices == [indices["parser"]]

        vocab.unregister_codebase("gone")
        assert vocab._get_vocab()["parser"] == indices["parser"]
        assert vocab._get_doc_freq()["parser"] == 0

        after = vocab.vectorize_query("parsr", fuzzy_threshold=0.7)
        assert after.indices == [indices["parse"]]
        total = vocab.total_docs
        idf = global_vocab_module.math.log((total + 1) / (1 + 1)) + 1
        assert after.values == [idf * levenshtein_similarity("parsr", "parse")]
        vocab.close()

    def test_no_fuzzy_match_without_live_candidate(self, tmp_path):
        vocab = GlobalVocabulary(db_path=tmp_path / "fz.db")
        vocab.register_codebase("live", [{"unrelated"}])
        vocab.register_codebase("gone", [{"parser"}])
        vocab.unregister_codebase("gone")

        assert vocab.vectorize_query("parsr", fuzzy_threshold=0.7).indices == []
        assert vocab._find_fuzzy_match("parsr", vocab._get_vocab(), vocab._get_doc_freq(), 0.7) == (
            None,
            0.0,
        )
        vocab.close()

    def test_exact_match_on_zero_frequency_token_unchanged(self, tmp_path):
        vocab = GlobalVocabulary(db_path=tmp_path / "fz.db")
        vocab.register_codebase("live", [{"unrelated"}])
        vocab.register_codebase("gone", [{"parser"}])
        vocab.unregister_codebase("gone")

        result = vocab.vectorize_query("parser")
        assert result.indices == [vocab._get_vocab()["parser"]]
        total = vocab.total_docs
        assert result.values == [global_vocab_module.math.log((total + 1) / 1) + 1]
        vocab.close()


@pytest.fixture
def index_builds(monkeypatch):
    """Record every FuzzyCandidateIndex that GlobalVocabulary builds."""
    builds: list[FuzzyCandidateIndex] = []

    class RecordingIndex(FuzzyCandidateIndex):
        def __init__(self, tokens):
            super().__init__(tokens)
            builds.append(self)

    monkeypatch.setattr(global_vocab_module, "FuzzyCandidateIndex", RecordingIndex)
    return builds


class TestFuzzyCandidateIndexLifecycle:
    """The candidate index is built lazily per vocab/doc_freq snapshot, reused
    for that snapshot, and dropped with the other caches."""

    def test_workers_share_each_fuzzy_snapshot(self, tmp_path, monkeypatch, index_builds):
        path = tmp_path / "fz.db"
        with GlobalVocabulary(path, cache_ttl=3600) as reader, GlobalVocabulary(path) as writer:
            reader.register_codebase("cb", [{"parser", "parse"}])
            assert reader.vectorize_query("parsr").indices
            indices = reader._get_vocab()
            scans = MagicMock(wraps=reader._read_maps)
            monkeypatch.setattr(reader, "_read_maps", scans)
            barrier = threading.Barrier(6, timeout=5)

            def query():
                barrier.wait()
                return reader.vectorize_query("parsr").indices

            def batch(match):
                scans.reset_mock()
                index_builds.clear()
                results = [pool.submit(query) for _ in range(barrier.parties)]
                expected = [indices[match]]
                assert [f.result(timeout=5) for f in results] == [expected] * barrier.parties
                return scans.call_count, len(index_builds)

            with concurrent.futures.ThreadPoolExecutor(barrier.parties) as pool:
                warm = batch("parser")
                reader.update_codebase_incremental("cb", [], [{"parser"}], 0)
                local = batch("parse")
                writer.register_codebase("cb", [{"parser"}])
                external = batch("parser")
            assert (warm, local, external) == ((0, 0), (1, 1), (1, 1))

    def test_not_rebuilt_between_lookups_on_same_snapshot(self, tmp_path, index_builds):
        vocab = GlobalVocabulary(db_path=tmp_path / "fz.db", cache_ttl=3600)
        vocab.register_codebase("cb", [{"parse", "alpha"}])

        vocab.vectorize_query("alpha parse")
        vocab.vectorize_query("parsr", fuzzy=False)
        assert index_builds == []
        assert vocab._cache_observer is None

        vocab.vectorize_query("parsr alpah betta", fuzzy_threshold=0.7)
        vocab.vectorize_query("parsr", fuzzy_threshold=0.7)
        vocab._find_fuzzy_match("alpah", vocab._get_vocab(), vocab._get_doc_freq(), 0.6)

        assert len(index_builds) == 1
        assert vocab._fuzzy_index_cache is not None
        assert vocab._fuzzy_index_cache[2] is index_builds[0]
        vocab.close()

    def test_rebuilt_after_invalidation(self, tmp_path, index_builds):
        vocab = GlobalVocabulary(db_path=tmp_path / "fz.db", cache_ttl=3600)
        vocab.register_codebase("cb", [{"parse"}])
        vocab.vectorize_query("parsr", fuzzy_threshold=0.7)
        assert len(index_builds) == 1

        vocab.invalidate_cache()
        assert vocab._fuzzy_index_cache is None

        vocab.vectorize_query("parsr", fuzzy_threshold=0.7)
        assert len(index_builds) == 2
        assert vocab._fuzzy_index_cache is not None
        assert vocab._fuzzy_index_cache[0] is vocab._vocab_cache
        assert vocab._fuzzy_index_cache[1] is vocab._doc_freq_cache
        vocab.close()

    def test_rebuilt_after_ttl_expiry(self, tmp_path, index_builds):
        vocab = GlobalVocabulary(db_path=tmp_path / "fz.db", cache_ttl=3600)
        vocab.register_codebase("cb", [{"parse"}])
        vocab.vectorize_query("parsr", fuzzy_threshold=0.7)
        first_snapshot = vocab._vocab_cache
        assert len(index_builds) == 1

        # Age the cache past its TTL instead of waiting for it.
        vocab._cache_timestamp -= 7200
        vocab.vectorize_query("parsr", fuzzy_threshold=0.7)

        assert vocab._vocab_cache is not first_snapshot
        assert len(index_builds) == 2
        assert vocab._fuzzy_index_cache is not None
        assert vocab._fuzzy_index_cache[2] is index_builds[1]
        vocab.close()

    def test_token_live_after_register_is_found(self, tmp_path):
        vocab = GlobalVocabulary(db_path=tmp_path / "fz.db", cache_ttl=3600)
        vocab.register_codebase("base", [{"alpha"}])
        assert vocab.vectorize_query("parsr", fuzzy_threshold=0.7).indices == []

        vocab.register_codebase("new", [{"parser"}])

        assert vocab.vectorize_query("parsr", fuzzy_threshold=0.7).indices == [
            vocab._get_vocab()["parser"]
        ]
        vocab.close()

    def test_token_live_after_incremental_update_is_found(self, tmp_path):
        vocab = GlobalVocabulary(db_path=tmp_path / "fz.db", cache_ttl=3600)
        vocab.register_codebase("cb", [{"alpha"}, {"parser"}])
        vocab.update_codebase_incremental(
            "cb", added_tokens=[], removed_tokens=[{"parser"}], net_doc_change=-1
        )
        assert vocab._get_doc_freq()["parser"] == 0
        assert vocab.vectorize_query("parsr", fuzzy_threshold=0.7).indices == []

        vocab.update_codebase_incremental(
            "cb", added_tokens=[{"parser"}], removed_tokens=[], net_doc_change=1
        )

        assert vocab.vectorize_query("parsr", fuzzy_threshold=0.7).indices == [
            vocab._get_vocab()["parser"]
        ]
        vocab.close()

    def test_index_tied_to_both_snapshot_objects(self, tmp_path):
        """A cached index is not used with a doc_freq snapshot it was not built from."""
        vocab = GlobalVocabulary(db_path=tmp_path / "fz.db", cache_ttl=3600)
        vocab.register_codebase("cb", [{"parser", "parse"}])
        snapshot = vocab._get_vocab()
        doc_freq = vocab._get_doc_freq()
        assert vocab._find_fuzzy_match("parsr", snapshot, doc_freq, 0.7)[0] == "parser"

        newer_doc_freq = {**doc_freq, "parser": 0}
        assert vocab._find_fuzzy_match("parsr", snapshot, newer_doc_freq, 0.7)[0] == "parse"
        vocab.close()

    def test_index_for_superseded_snapshot_is_not_published(self, tmp_path):
        """A lookup on a snapshot that was invalidated meanwhile does not repopulate the cache."""
        vocab = GlobalVocabulary(db_path=tmp_path / "fz.db", cache_ttl=3600)
        vocab.register_codebase("cb", [{"parser"}])
        snapshot = vocab._get_vocab()
        doc_freq = vocab._get_doc_freq()
        vocab.invalidate_cache()

        assert vocab._find_fuzzy_match("parsr", snapshot, doc_freq, 0.7)[0] == "parser"
        assert vocab._fuzzy_index_cache is None
        vocab.close()
