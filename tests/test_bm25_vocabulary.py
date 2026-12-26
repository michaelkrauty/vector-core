import math
import random
import sqlite3
import sys
from pathlib import Path

import pytest

from vector_core.embeddings.global_vocab import GlobalVocabulary
from vector_core.embeddings.sparse import bm25_weight


@pytest.mark.parametrize(
    ("count", "length", "average", "k1", "b", "expected"),
    [
        (2, 4, 2, 1.2, 0.75, 4.4 / 4.1),
        (3, 100, 2, 1.2, 0, 6.6 / 4.2),
        (2, 100, 0, 1.2, 0.75, 4.4 / 3.2),
    ],
)
def test_bm25_hand_values(  # noqa: PLR0917
    count: int, length: int, average: float, k1: float, b: float, expected: float
) -> None:
    assert bm25_weight(count, length, average, k1, b) == pytest.approx(expected)


@pytest.mark.parametrize("length", [1, 1000])
def test_largest_k1_gives_finite_weights(length: int) -> None:
    weight = bm25_weight(5, length, 2, sys.float_info.max, 0.75)
    assert weight == pytest.approx(5 / (0.25 + 0.75 * length / 2))


def test_document_and_query_weights(tmp_path: Path) -> None:
    vocab = GlobalVocabulary(tmp_path / "vocab.db", bm25_k1=2, bm25_b=1)
    try:
        vocab.register_codebase("a", [{"alpha", "beta"}, {"alpha"}])
        alpha = vocab._get_vocab()["alpha"]
        doc = vocab.vectorize_document("alpha alpha beta")
        assert dict(zip(doc.indices, doc.values, strict=True))[alpha] == pytest.approx(
            6 / (2 + 2 * 2 / 1.5)
        )
        override = vocab.vectorize_document("alpha alpha beta", bm25_k1=1, bm25_b=0)
        assert dict(zip(override.indices, override.values, strict=True))[alpha] == pytest.approx(
            4 / 3
        )
        assert vocab.vectorize_query("alpha alpha").values == [1.0]
    finally:
        vocab.close()


def test_default_bm25_settings(tmp_path: Path) -> None:
    vocab = GlobalVocabulary(tmp_path / "vocab.db")
    try:
        assert (vocab.bm25_k1, vocab.bm25_b) == (1.2, 0.75)
    finally:
        vocab.close()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        *((name, value) for name in ("bm25_k1", "bm25_b") for value in (math.nan, math.inf, -0.1)),
        ("bm25_k1", -math.inf),
        ("bm25_b", 1.1),
    ],
)
def test_unusable_bm25_parameters_are_rejected(tmp_path: Path, name: str, value: float) -> None:
    """They would make sparse weights nan, infinite or negative."""
    with pytest.raises(ValueError, match=f"{name} must be a finite number"):
        GlobalVocabulary(tmp_path / "vocab.db", **{name: value})
    vocab = GlobalVocabulary(tmp_path / "vocab.db")
    try:
        vocab.register_codebase("a", [{"alpha"}])
        with pytest.raises(ValueError, match=f"{name} must be a finite number"):
            vocab.vectorize_document("alpha", **{name: value})
    finally:
        vocab.close()


def test_average_length_tracks_seeded_updates(tmp_path: Path) -> None:
    vocab = GlobalVocabulary(tmp_path / "vocab.db")
    rng = random.Random(41)
    codebases: dict[str, list[set[str]]] = {}
    try:
        for _ in range(100):
            name = rng.choice(["one", "two", "three"])
            action = rng.randrange(4)
            doc = set(rng.sample(["alpha", "beta", "gamma", "delta"], rng.randrange(5)))
            if action == 0:
                codebases[name] = [doc]
                vocab.register_codebase(name, [doc])
            elif action == 1:
                codebases.setdefault(name, []).append(doc)
                vocab.update_codebase_incremental(name, [doc], [], 1)
            elif action == 2 and codebases.get(name):
                replaced = codebases[name].pop(0)
                codebases[name].append(doc)
                vocab.update_codebase_incremental(name, [doc], [replaced], 0)
            else:
                codebases.pop(name, None)
                vocab.unregister_codebase(name)
            docs = [d for group in codebases.values() for d in group]
            assert vocab.average_length == pytest.approx(
                sum(map(len, docs)) / len(docs) if docs else 0
            )
    finally:
        vocab.close()


@pytest.fixture
def old_database(tmp_path: Path) -> Path:
    """A database of v1.14.0 with two documents, of two tokens and of one."""
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.executescript("""
        CREATE TABLE vocabulary (token TEXT PRIMARY KEY, idx INTEGER UNIQUE NOT NULL,
            doc_freq INTEGER DEFAULT 0, created_at REAL NOT NULL);
        CREATE TABLE codebase_contributions (codebase_id TEXT NOT NULL, token TEXT NOT NULL,
            doc_freq INTEGER NOT NULL, PRIMARY KEY (codebase_id, token));
        CREATE TABLE codebase_doc_counts (codebase_id TEXT PRIMARY KEY,
            doc_count INTEGER NOT NULL, last_updated REAL NOT NULL);
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO metadata VALUES ('schema_version', '1');
        INSERT INTO vocabulary VALUES ('alpha', 7, 2, 1), ('beta', 12, 1, 1);
        INSERT INTO codebase_contributions VALUES ('old', 'alpha', 2), ('old', 'beta', 1);
        INSERT INTO codebase_doc_counts VALUES ('old', 2, 1);
        """)
    conn.close()
    return path


def test_old_database_opens_with_its_token_ids_and_exact_lengths(old_database: Path) -> None:
    vocab = GlobalVocabulary(old_database)
    try:
        assert vocab._get_vocab() == {"alpha": 7, "beta": 12}
        assert vocab.average_length == 1.5
        version = "SELECT value FROM metadata WHERE key = 'schema_version'"
        assert vocab._get_conn().execute(version).fetchone()[0] == "1"
    finally:
        vocab.close()


def test_missing_length_is_not_counted_as_zero(old_database: Path) -> None:
    vocab = GlobalVocabulary(old_database)
    with vocab:
        vocab.register_codebase("new", [{"gamma"}])
        conn = vocab._get_conn()
        with conn:
            conn.execute(
                "UPDATE codebase_doc_counts SET total_length = NULL WHERE codebase_id = 'old'"
            )
        assert vocab.average_length == 1
        vocab.update_codebase_incremental("old", [{"gamma"}], [], 1)
        assert vocab.average_length == pytest.approx(5 / 4)


@pytest.mark.parametrize(
    "count",
    [
        "INSERT OR REPLACE INTO codebase_doc_counts (codebase_id, doc_count, last_updated) "
        "VALUES ('old', 3, 2)",
        "INSERT INTO codebase_doc_counts (codebase_id, doc_count, last_updated) "
        "VALUES ('old', 1, 2) ON CONFLICT(codebase_id) DO UPDATE "
        "SET doc_count = MAX(doc_count + 1, 0), last_updated = 2",
    ],
    ids=["registration", "incremental"],
)
@pytest.mark.parametrize("refresh", ["reopen", "write"])
def test_old_release_may_keep_writing(old_database: Path, count: str, refresh: str) -> None:
    """v1.14.0 adds a third document, of one token, and knows nothing of lengths."""
    vocab = GlobalVocabulary(old_database)
    try:
        with sqlite3.connect(old_database) as old:
            old.execute("UPDATE codebase_contributions SET doc_freq = 3 WHERE token = 'alpha'")
            old.execute(count)
        old.close()
        assert vocab.average_length == 0  # Unknown rather than out of date
        assert vocab.vectorize_document("alpha alpha").values == pytest.approx([4.4 / 3.2])
        if refresh == "write":
            vocab.register_codebase("new", [{"gamma"}, {"alpha", "beta", "gamma"}])
            assert vocab.average_length == pytest.approx((4 + 4) / (3 + 2))
        else:
            vocab.close()
            vocab = GlobalVocabulary(old_database)
            assert vocab.average_length == pytest.approx(4 / 3)
    finally:
        vocab.close()


def test_known_vectorization_uses_indexed_lookup(tmp_path: Path) -> None:
    vocab = GlobalVocabulary(tmp_path / "vocab.db")
    try:
        vocab.register_codebase("a", [{"alpha", "beta"}])
        queries: list[str] = []
        vocab._get_conn().set_trace_callback(queries.append)
        vocab.vectorize_document("alpha")
        vocab.vectorize_query("alpha")
        selects = [q.lower() for q in queries if "from vocabulary" in q.lower()]
        assert selects and all("where" in q for q in selects)
        queries.clear()
        vocab.vectorize_query("alhpa")
        vocab.vectorize_query("alhpa")
        scans = [q for q in queries if "from vocabulary" in q.lower() and "where" not in q.lower()]
        assert len(scans) == 1  # One pass for both maps, reused by the next query.
    finally:
        vocab.close()


def test_query_idf_and_document_bm25_combine_in_score(tmp_path: Path) -> None:
    vocab = GlobalVocabulary(tmp_path / "vocab.db")
    try:
        vocab.register_codebase("a", [{"alpha"}, {"beta"}])
        document = vocab.vectorize_document("alpha alpha")
        query = vocab.vectorize_query("alpha")
        assert query.values == pytest.approx([1 + math.log(3 / 2)])
        assert document.values == pytest.approx([4.4 / 3.2])
        assert document.values[0] * query.values[0] == pytest.approx(
            (4.4 / 3.2) * (1 + math.log(3 / 2))
        )
    finally:
        vocab.close()


def test_incremental_update_preserves_other_codebase(tmp_path: Path) -> None:
    vocab = GlobalVocabulary(tmp_path / "vocab.db")
    try:
        vocab.register_codebase("a", [{"alpha", "shared"}])
        vocab.register_codebase("b", [{"beta", "shared"}])
        queries: list[str] = []
        conn = vocab._get_conn()
        conn.set_trace_callback(queries.append)
        vocab.update_codebase_incremental("a", [{"gamma"}], [{"alpha", "shared"}], 0)
        rows = conn.execute(
            "SELECT token, doc_freq FROM codebase_contributions WHERE codebase_id = 'b'"
        ).fetchall()
        assert {tuple(row) for row in rows} == {("beta", 1), ("shared", 1)}
        deletes = [q.lower() for q in queries if q.lower().lstrip().startswith("delete")]
        assert deletes and all("codebase_id" in q for q in deletes)
        reads = [q.lower() for q in queries if "from vocabulary" in q.lower()]
        assert reads and all("where token" in q or "max(idx)" in q for q in reads)
        assert vocab._get_doc_freq()["shared"] == 1
    finally:
        vocab.close()
