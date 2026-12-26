"""Global vocabulary for cross-codebase sparse vector search.

Enables comparable sparse scores across codebases by:
- Maintaining a single global vocabulary (token -> index mapping)
- Storing BM25 term-frequency weights in documents, without IDF
- Computing IDF at query time from global corpus statistics
"""

import logging
import math
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from itertools import chain
from pathlib import Path
from typing import Any

from vector_core.config import finite_number
from vector_core.embeddings.sparse import SparseVector, bm25_weight
from vector_core.embeddings.tokenization import (
    DEFAULT_STOP_TOKENS,
    FuzzyCandidateIndex,
    correctable_tokens,
    default_tokenize,
    former_tokens,
)
from vector_core.settings import settings
from vector_core.utils.locking import file_lock
from vector_core.utils.sqlite import SQLiteConfig, ThreadSafeSQLiteStore, keeps_open

logger = logging.getLogger(__name__)

# Schema version for migrations
SCHEMA_VERSION = 1
SQLITE_MAX_INTEGER = 2**63 - 1

# Bound on tokens per lookup, to stay clear of SQLite's limit on bound
# parameters while keeping the number of round trips small.
_CONTRIBUTION_QUERY_BATCH = 500


@contextmanager
def _read_snapshot(conn: sqlite3.Connection) -> Iterator[None]:
    """Pin all lookups for one vector, without ending a caller's transaction."""
    if conn.in_transaction:
        yield
    else:
        with conn:
            conn.execute("BEGIN")
            yield


def _total_documents(conn: sqlite3.Connection) -> int:
    (total,) = conn.execute("SELECT SUM(doc_count) FROM codebase_doc_counts").fetchone()
    return int(total or 0)


def average_document_length(conn: sqlite3.Connection) -> float:
    """Mean number of distinct tokens per document, or 0.0 while it is unknown.

    Codebases without a current total are left out, and so is every one in a
    database that no current release has opened for writing yet.
    """
    try:
        length, documents = conn.execute(
            "SELECT TOTAL(total_length), TOTAL(doc_count) FROM codebase_doc_counts "
            "WHERE length_updated = last_updated AND total_length IS NOT NULL"
        ).fetchone()
    except sqlite3.OperationalError as error:
        if "no such column" not in str(error):
            raise
        return 0.0
    return length / documents if documents else 0.0


class GlobalVocabulary(ThreadSafeSQLiteStore):
    """
    Thread-safe global vocabulary with SQLite persistence.

    Key design principles:
    - Append-only vocabulary indices (tokens never change index once assigned)
    - Per-codebase contribution tracking for clean removal
    - BM25 document vectors (TF and length only), IDF computed at query time
    - Per-thread connections and a shared observer for fuzzy cache invalidation

    A document's length is its number of distinct tokens. Registration records
    each document as a token set, so the lengths of a codebase always add up to
    its document frequencies, also after incremental updates and in databases
    from releases that did not record lengths.

    Usage:
        # Preferred: Use singleton for shared vocabulary
        vocab = GlobalVocabulary.get_instance()

        # Or create standalone instance
        vocab = GlobalVocabulary()

        # During indexing
        tokens_per_doc = [set(tokenize(doc)) for doc in documents]
        vocab.register_codebase("my_codebase", tokens_per_doc)

        for doc in documents:
            sparse_vec = vocab.vectorize_document(doc)
            # Store sparse_vec in Qdrant

        # During search
        query_vec = vocab.vectorize_query(query_text)
        # Use query_vec for sparse search
    """

    # Singleton instance for shared vocabulary across components
    _instance: "GlobalVocabulary | None" = None
    _instance_lock: threading.Lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "GlobalVocabulary":
        """
        Get or create the singleton GlobalVocabulary instance.

        This ensures all components (indexers, search engines) share the same
        vocabulary and IDF statistics. The instance is thread-safe.

        Uses lock-first pattern to prevent race conditions. The performance
        overhead is negligible since get_instance() is called infrequently
        (once per component initialization).

        Returns:
            Shared GlobalVocabulary instance
        """
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """
        Reset the singleton instance (primarily for testing).

        Closes the existing instance and clears the singleton reference.
        """
        with cls._instance_lock:
            if cls._instance is not None:
                cls._instance.close()
                cls._instance = None

    def __init__(
        self,
        db_path: Path | None = None,
        min_token_length: int = 2,
        stop_tokens: set[str] | None = None,
        cache_ttl: float | None = None,
        synchronous: str = "NORMAL",
        *,
        bm25_k1: float | None = None,
        bm25_b: float | None = None,
    ):
        """
        Initialize global vocabulary.

        Args:
            db_path: Path to SQLite database. Default: ~/.cache/vector-core/global_vocabulary.db
            min_token_length: Minimum token length to include
            stop_tokens: Set of stop tokens to filter. Default: common English words.
            cache_ttl: Cache TTL in seconds for multi-server consistency.
                       Default: settings.global_vocab_cache_ttl (5s).
                       Lower values improve consistency when multiple servers share the DB.
            synchronous: SQLite durability mode. Use ``FULL`` when coordinating
                         this database with an external write-ahead intent.
            bm25_k1: How slowly repeated terms saturate in document vectors.
                     Default: settings.bm25_k1 (1.2).
            bm25_b: How strongly document vectors discount length, from 0 (not at
                    all) to 1. Default: settings.bm25_b (0.75).
        """
        db_path = db_path or (settings.cache_dir / "global_vocabulary.db")
        super().__init__(db_path, config=SQLiteConfig(synchronous=synchronous))
        self.min_token_length = min_token_length
        self.stop_tokens = stop_tokens if stop_tokens is not None else DEFAULT_STOP_TOKENS
        self.bm25_k1 = finite_number(
            "bm25_k1", bm25_k1 if bm25_k1 is not None else settings.bm25_k1
        )
        self.bm25_b = finite_number(
            "bm25_b", bm25_b if bm25_b is not None else settings.bm25_b, maximum=1
        )

        # In-memory caches (refreshed from DB as needed)
        self._vocab_cache: dict[str, int] | None = None
        self._doc_freq_cache: dict[str, int] | None = None
        self._total_docs_cache: int | None = None
        # Fuzzy-match candidates (live tokens grouped by length) together with
        # the vocab and doc_freq snapshot objects they were built from.
        self._fuzzy_index_cache: (
            tuple[dict[str, int], dict[str, int], FuzzyCandidateIndex] | None
        ) = None
        self._cache_lock = threading.Lock()
        self._cache_observer: sqlite3.Connection | None = None
        self._cache_version: int | None = None
        # Cache TTL for multi-server consistency (configurable via settings)
        self._cache_ttl = cache_ttl if cache_ttl is not None else settings.global_vocab_cache_ttl
        self._cache_timestamp: float = 0.0

        self._ensure_parent_dir()
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database schema."""
        conn = self._get_conn()

        # Core vocabulary mapping (append-only)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS vocabulary (
                token TEXT PRIMARY KEY,
                idx INTEGER UNIQUE NOT NULL,
                doc_freq INTEGER DEFAULT 0,
                created_at REAL NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_vocab_idx ON vocabulary(idx)")

        # Per-codebase doc_freq contributions
        conn.execute("""
            CREATE TABLE IF NOT EXISTS codebase_contributions (
                codebase_id TEXT NOT NULL,
                token TEXT NOT NULL,
                doc_freq INTEGER NOT NULL,
                PRIMARY KEY (codebase_id, token)
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_contrib_codebase ON codebase_contributions(codebase_id)"
        )

        # Codebase document counts and summed document lengths. The sum is current
        # while length_updated equals last_updated, the only one of the two that
        # releases without document lengths write.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS codebase_doc_counts (
                codebase_id TEXT PRIMARY KEY,
                doc_count INTEGER NOT NULL,
                last_updated REAL NOT NULL,
                total_length INTEGER,
                length_updated REAL
            )
        """)

        # Metadata
        conn.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)

        conn.commit()

        # Check/set schema version
        cursor = conn.execute("SELECT value FROM metadata WHERE key = 'schema_version'")
        row = cursor.fetchone()
        if row is None:
            # New database - set schema version
            conn.execute(
                "INSERT INTO metadata (key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO NOTHING",
                (str(SCHEMA_VERSION),),
            )
            conn.commit()
            row = conn.execute("SELECT value FROM metadata WHERE key = 'schema_version'").fetchone()
        db_version = int(row[0])
        if db_version > SCHEMA_VERSION:
            raise ValueError(
                f"Database schema version ({db_version}) is newer than supported "
                f"({SCHEMA_VERSION}). Please update vector-core."
            )
        # Future: add migration logic here if db_version < SCHEMA_VERSION
        if self._lacks_lengths(conn):
            try:
                with file_lock(self.db_path, timeout=5.0), self._conn_lock, conn:
                    conn.execute("BEGIN IMMEDIATE")
                    self._fill_lengths(conn)
            except (TimeoutError, sqlite3.OperationalError):
                # Only length normalization needs them, and the next write or open retries.
                logger.debug("Vocabulary is busy; document lengths stay unknown", exc_info=True)

    @staticmethod
    def _lacks_lengths(conn: sqlite3.Connection) -> bool:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(codebase_doc_counts)")}
        return (
            not {"length_updated", "total_length"} <= columns
            or conn.execute(
                "SELECT 1 FROM codebase_doc_counts "
                "WHERE length_updated IS NOT last_updated OR total_length IS NULL LIMIT 1"
            ).fetchone()
            is not None
        )

    @staticmethod
    def _fill_lengths(conn: sqlite3.Connection, *, recompute: bool = False) -> None:
        """Record missing document-length totals, within the caller's write transaction.

        Older releases sharing the database ignore the extra columns, but would
        refuse a newer schema version, so that stays the same. The total of a
        codebase they write is out of date, and is replaced here.
        ``recompute`` also replaces the totals that are current.
        """
        columns = {row[1] for row in conn.execute("PRAGMA table_info(codebase_doc_counts)")}
        for column, kind in (("total_length", "INTEGER"), ("length_updated", "REAL")):
            if column not in columns:
                conn.execute(f"ALTER TABLE codebase_doc_counts ADD COLUMN {column} {kind}")
        conn.execute(
            """
            UPDATE codebase_doc_counts SET length_updated = last_updated, total_length = (
                SELECT CAST(TOTAL(doc_freq) AS INTEGER) FROM codebase_contributions
                WHERE codebase_contributions.codebase_id = codebase_doc_counts.codebase_id
            ) WHERE length_updated IS NOT last_updated OR total_length IS NULL OR ?
            """,
            (recompute,),
        )

    def _clear_caches_locked(self) -> None:
        """Drop every in-memory cache. The caller must hold _cache_lock."""
        self._vocab_cache = None
        self._doc_freq_cache = None
        self._total_docs_cache = None
        self._fuzzy_index_cache = None
        self._cache_version = None
        self._cache_timestamp = 0.0

    def _close_connections(self) -> None:
        # keeps_open defers this until the last active query finishes.
        super()._close_connections()
        with self._cache_lock:
            if self._cache_observer is not None:
                self._cache_observer.close()
                self._cache_observer = None
            self._clear_caches_locked()

    def _invalidate_cache(self) -> None:
        """Invalidate all in-memory caches."""
        with self._cache_lock:
            self._clear_caches_locked()

    def invalidate_cache(self) -> None:
        """Discard process-local vocabulary snapshots before a coordinated read."""
        self._invalidate_cache()

    def _data_version(self, conn: sqlite3.Connection) -> int:
        """Observe all writers from one read-only connection under _cache_lock."""
        if self._cache_observer is None:
            # Use the file SQLite opened, even if the working directory changed.
            filename = conn.execute("PRAGMA database_list").fetchone()[2]
            if not filename:  # A private in-memory database has no other reader.
                return conn.total_changes
            self._cache_observer = sqlite3.connect(
                f"{Path(filename).as_uri()}?mode=ro", uri=True, check_same_thread=False
            )
        return int(self._cache_observer.execute("PRAGMA data_version").fetchone()[0])

    @staticmethod
    def _read_maps(conn: sqlite3.Connection) -> tuple[dict[str, int], dict[str, int], int]:
        """Share the token strings between the two maps, without buffering all rows."""
        vocab: dict[str, int] = {}
        frequencies: dict[str, int] = {}
        with _read_snapshot(conn):
            rows = conn.execute("SELECT token, idx, doc_freq FROM vocabulary")
            for token, idx, frequency in rows:
                vocab[token] = idx
                frequencies[token] = frequency
            total = _total_documents(conn)
        return vocab, frequencies, total

    @keeps_open
    def _snapshot(
        self, conn: sqlite3.Connection | None = None
    ) -> tuple[dict[str, int], dict[str, int], int]:
        """Return the TTL snapshot, checking for intervening commits for a live query.

        SQLite data versions are comparable only on the same connection. All
        threads sample the same observer before starting a read. A racing commit
        can then cause an extra refresh but never label old maps with a new version.
        """
        live = conn is not None
        conn = conn or self._get_conn()
        if conn.in_transaction:
            # Do not publish a caller's older snapshot or uncommitted data.
            return self._read_maps(conn)
        with self._cache_lock:
            cached = None
            if (
                self._vocab_cache is not None
                and self._doc_freq_cache is not None
                and self._total_docs_cache is not None
                and time.monotonic() - self._cache_timestamp < self._cache_ttl
            ):
                cached = self._vocab_cache, self._doc_freq_cache, self._total_docs_cache
                if not live:
                    return cached
            version = self._data_version(conn)
            if cached is not None and self._cache_version == version:
                return cached
            snapshot = self._read_maps(conn)
            self._vocab_cache, self._doc_freq_cache, self._total_docs_cache = snapshot
            self._fuzzy_index_cache = None
            self._cache_timestamp = time.monotonic()
            self._cache_version = version
            return snapshot

    def _get_vocab(self) -> dict[str, int]:
        """Get vocabulary mapping (token -> index), using cache with TTL."""
        return self._snapshot()[0]

    def _get_doc_freq(self) -> dict[str, int]:
        """Get document frequency mapping (token -> count), using cache with TTL."""
        return self._snapshot()[1]

    @property
    @keeps_open
    def total_docs(self) -> int:
        """Total document count across all codebases."""
        return _total_documents(self._get_conn())

    @property
    @keeps_open
    def average_length(self) -> float:
        """Mean number of distinct tokens per registered document; 0.0 if unknown."""
        return average_document_length(self._get_conn())

    @property
    @keeps_open
    def vocab_size(self) -> int:
        """Total unique tokens in vocabulary."""
        return int(self._get_conn().execute("SELECT COUNT(*) FROM vocabulary").fetchone()[0])

    @keeps_open
    def get_codebase_doc_count(self, codebase_id: str) -> int:
        """Get document count for a specific codebase."""
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT doc_count FROM codebase_doc_counts WHERE codebase_id = ?", (codebase_id,)
        )
        row = cursor.fetchone()
        return row[0] if row else 0

    @keeps_open
    def get_tokens_by_indices(self, indices: list[int]) -> dict[int, str]:
        """Return the current token for every requested sparse index.

        Vocabulary indices are append-only, so this mapping is suitable for
        inspecting and recovering persisted sparse vectors. Missing indices
        raise instead of silently producing a partial or guessed mapping.
        """
        unique_indices = list(dict.fromkeys(indices))
        if not unique_indices:
            return {}

        conn = self._get_conn()
        found: dict[int, str] = {}
        for start in range(0, len(unique_indices), 900):
            batch = unique_indices[start : start + 900]
            placeholders = ",".join("?" for _ in batch)
            rows = conn.execute(
                f"SELECT idx, token FROM vocabulary WHERE idx IN ({placeholders})",  # noqa: S608
                batch,
            ).fetchall()
            found.update(rows)

        missing = [index for index in unique_indices if index not in found]
        if missing:
            raise KeyError(f"unknown vocabulary indices: {missing}")
        return {index: found[index] for index in unique_indices}

    def vector_tokens(self, text: str, sparse_indices: Collection[int] | None) -> set[str] | None:
        """
        The tokens in the stored sparse vector of a document.

        Args:
            text: Text the vector was made from, or "" if it is not known
            sparse_indices: Indices of the vector, or None if there is none

        Returns:
            Set of tokens, or None without a vector or if it is of another
            vocabulary, such as one since deleted along with the cache directory
        """
        if sparse_indices is None:
            return None
        try:
            tokens = set(self.get_tokens_by_indices(list(sparse_indices)).values())
        except KeyError:
            return None
        # Indices of another vocabulary mean other words here.
        if text and not tokens <= {*self.tokenize(text), *former_tokens(text)}:
            return None
        return tokens

    def registered_tokens(self, text: str, sparse_indices: Collection[int] | None) -> set[str]:
        """
        The tokens a stored document was registered with, for retiring or replacing it.

        They are those of its stored sparse vector, since an earlier release may
        have split the text differently. Removing the tokens of today's split
        instead would leave the old ones counted for good.

        Args:
            text: Text of the document, which decides if its vector cannot
            sparse_indices: See vector_tokens()

        Returns:
            Set of tokens, for update_codebase_incremental() or register_codebase()
        """
        tokens = self.vector_tokens(text, sparse_indices)
        return set(self.tokenize(text)) if tokens is None else tokens

    def tokenize(self, text: str) -> list[str]:
        """
        Tokenize text for sparse vectorization (see default_tokenize).

        Args:
            text: Text to tokenize

        Returns:
            List of normalized tokens
        """
        return default_tokenize(text, self.min_token_length, self.stop_tokens)

    def _get_next_index(self, conn: sqlite3.Connection) -> int:
        """Get the next available vocabulary index."""
        cursor = conn.execute("SELECT MAX(idx) FROM vocabulary")
        row = cursor.fetchone()
        max_idx = row[0]
        return 0 if max_idx is None else max_idx + 1

    @staticmethod
    def _validate_total_doc_count(
        conn: sqlite3.Connection,
        codebase_id: str,
        replacement_count: int,
    ) -> None:
        """Ensure replacing one codebase count keeps the exact aggregate representable."""
        total = replacement_count
        rows = conn.execute(
            "SELECT doc_count FROM codebase_doc_counts WHERE codebase_id != ?",
            (codebase_id,),
        )
        for (count,) in rows:
            if type(count) is not int or count < 0 or count > SQLITE_MAX_INTEGER:
                raise RuntimeError("stored document count is outside the SQLite INTEGER range")
            total += count
            if total > SQLITE_MAX_INTEGER:
                raise OverflowError("total document count exceeds the SQLite INTEGER range")

    @staticmethod
    def _validate_frequency_delta(
        current: int,
        delta: int,
    ) -> None:
        """Ensure a positive aggregate-frequency delta cannot overflow SQLite."""
        if delta <= 0:
            return
        if type(current) is not int or current < 0 or current > SQLITE_MAX_INTEGER:
            raise RuntimeError("stored document frequency is outside the SQLite INTEGER range")
        if delta > SQLITE_MAX_INTEGER or current > SQLITE_MAX_INTEGER - delta:
            raise OverflowError("document frequency exceeds the SQLite INTEGER range")

    def register_codebase(
        self,
        codebase_id: str,
        tokens_per_doc: list[set[str]],
    ) -> int:
        """
        Register or update a codebase's vocabulary contribution.

        Call this during indexing with all document tokens.
        For updates, removes old contribution before adding new.

        Uses cross-process file locking to safely coordinate between
        multiple MCP servers sharing the same vocabulary database.

        Args:
            codebase_id: Unique identifier for the codebase
            tokens_per_doc: List of token sets, one per document

        Returns:
            Number of new tokens added to vocabulary
        """
        # Calculate new doc frequencies (outside lock for performance)
        new_doc_freq: Counter[str] = Counter()
        for doc_tokens in tokens_per_doc:
            for token in doc_tokens:
                new_doc_freq[token] += 1

        return self.register_codebase_frequencies(
            codebase_id,
            new_doc_freq,
            len(tokens_per_doc),
        )

    @keeps_open
    def register_codebase_frequencies(
        self,
        codebase_id: str,
        doc_frequencies: Mapping[str, int],
        doc_count: int,
    ) -> int:
        """Atomically replace a contribution from pre-aggregated frequencies.

        This is equivalent to :meth:`register_codebase` without retaining one
        token set per document, which is useful when reconstructing a large
        corpus from persisted sparse vectors.
        """
        if type(doc_count) is not int or doc_count < 0 or doc_count > SQLITE_MAX_INTEGER:
            raise ValueError("doc_count must be a non-negative signed 64-bit integer")
        new_doc_freq = Counter(doc_frequencies)
        invalid = {
            token: frequency
            for token, frequency in new_doc_freq.items()
            if not isinstance(token, str)
            or not token
            or type(frequency) is not int
            or frequency <= 0
            or frequency > doc_count
            or frequency > SQLITE_MAX_INTEGER
        }
        if invalid:
            raise ValueError("document frequencies must be positive and no greater than doc_count")
        new_tokens_count = 0

        # Cross-process file lock for multi-server coordination
        # (registration is infrequent, so lock overhead is acceptable)
        with file_lock(self.db_path, timeout=60.0):
            conn = self._get_conn()
            now = time.time()

            # Thread lock for within-process safety
            with self._conn_lock:
                # Begin transaction BEFORE any writes
                conn.execute("BEGIN IMMEDIATE")
                try:
                    self._fill_lengths(conn)
                    self._validate_total_doc_count(conn, codebase_id, doc_count)
                    # Remove old contribution if exists (within transaction)
                    self._remove_codebase_contribution(conn, codebase_id)

                    # Get current max index (must be inside transaction for consistency)
                    next_idx = self._get_next_index(conn)

                    # Get existing vocab (fresh read within transaction)
                    existing_tokens = self._lookup(conn, new_doc_freq)

                    # The batched lookup already has each frequency after removal.
                    for token, freq in new_doc_freq.items():
                        if token in existing_tokens:
                            self._validate_frequency_delta(existing_tokens[token][1], freq)
                            conn.execute(
                                "UPDATE vocabulary SET doc_freq = doc_freq + ? WHERE token = ?",
                                (freq, token),
                            )
                        else:
                            conn.execute(
                                """INSERT INTO vocabulary (token, idx, doc_freq, created_at)
                                VALUES (?, ?, ?, ?)""",
                                (token, next_idx, freq, now),
                            )
                            next_idx += 1
                            new_tokens_count += 1

                    # Store per-codebase contributions
                    conn.executemany(
                        """INSERT INTO codebase_contributions (codebase_id, token, doc_freq)
                        VALUES (?, ?, ?)""",
                        ((codebase_id, token, freq) for token, freq in new_doc_freq.items()),
                    )

                    # Update doc count
                    total_length = min(sum(new_doc_freq.values()), SQLITE_MAX_INTEGER)
                    conn.execute(
                        """INSERT OR REPLACE INTO codebase_doc_counts
                        (codebase_id, doc_count, last_updated, total_length, length_updated)
                        VALUES (?, ?, ?, ?, ?)""",
                        (codebase_id, doc_count, now, total_length, now),
                    )

                    conn.commit()
                except sqlite3.IntegrityError as e:
                    conn.rollback()
                    logger.error(f"Integrity error registering codebase {codebase_id}: {e}")
                    raise
                except sqlite3.OperationalError as e:
                    conn.rollback()
                    error_msg = str(e).lower()
                    if "locked" in error_msg or "busy" in error_msg:
                        logger.warning(f"Database locked during codebase registration: {e}")
                    logger.error(f"Operational error registering codebase {codebase_id}: {e}")
                    raise
                except sqlite3.Error as e:
                    conn.rollback()
                    logger.error(f"SQLite error registering codebase {codebase_id}: {e}")
                    raise
                except BaseException:
                    # Python parameter binding can fail outside sqlite3.Error
                    # (for example, integers wider than SQLite's signed 64-bit
                    # range). Never leave BEGIN IMMEDIATE holding the writer lock.
                    conn.rollback()
                    raise

        self._invalidate_cache()
        return new_tokens_count

    def _remove_codebase_contribution(
        self,
        conn: sqlite3.Connection,
        codebase_id: str,
    ) -> None:
        """Remove a codebase's contribution from global doc_freq."""
        # Stream the old contribution directly into the updates. Its tokens
        # can number in the millions during a full replacement.
        contributions = conn.execute(
            "SELECT doc_freq, token FROM codebase_contributions WHERE codebase_id = ?",
            (codebase_id,),
        )
        conn.executemany(
            "UPDATE vocabulary SET doc_freq = MAX(doc_freq - ?, 0) WHERE token = ?",
            contributions,
        )
        conn.execute(
            "DELETE FROM codebase_contributions WHERE codebase_id = ?",
            (codebase_id,),
        )
        # A codebase can have a document count but no token contributions.
        conn.execute(
            "DELETE FROM codebase_doc_counts WHERE codebase_id = ?",
            (codebase_id,),
        )

    @keeps_open
    def unregister_codebase(self, codebase_id: str) -> None:
        """
        Remove a codebase's vocabulary contribution.

        Call when deleting a codebase from the index.

        Uses cross-process file locking to safely coordinate between
        multiple MCP servers sharing the same vocabulary database.

        Args:
            codebase_id: Unique identifier for the codebase
        """
        # Cross-process file lock for multi-server coordination
        with file_lock(self.db_path, timeout=60.0):
            conn = self._get_conn()

            with self._conn_lock:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    self._remove_codebase_contribution(conn, codebase_id)
                    conn.commit()
                except sqlite3.OperationalError as e:
                    conn.rollback()
                    error_msg = str(e).lower()
                    if "locked" in error_msg or "busy" in error_msg:
                        logger.warning(f"Database locked during codebase unregistration: {e}")
                    logger.error(f"Operational error unregistering codebase {codebase_id}: {e}")
                    raise
                except sqlite3.Error as e:
                    conn.rollback()
                    logger.error(f"SQLite error unregistering codebase {codebase_id}: {e}")
                    raise
                except BaseException:
                    conn.rollback()
                    raise

        self._invalidate_cache()

    def _contribution_deltas(
        self,
        conn: sqlite3.Connection,
        codebase_id: str,
        added_freq: Counter[str],
        removed_freq: Counter[str],
    ) -> dict[str, int]:
        """Effective per-token change to this codebase's contribution.

        A codebase can only take back what it put in, so a token settles at
        ``max(existing + added - removed, 0)`` and the returned delta is that
        minus ``existing``. Applying the caller's raw figures to the global
        counter and to the per-codebase contribution independently is what lets
        the aggregate drift away from the sum of the contributions: an
        over-removal consumes another codebase's share of a shared token, and
        clamping the aggregate afterwards hides that rather than preventing it.
        Deriving both from one delta keeps them in step, and it settles a call
        that both adds and removes the same token on the same answer.

        Only tokens with a removal need their current contribution read: a
        purely added token settles at ``existing + added`` whatever ``existing``
        is. An addition-only call therefore reads nothing, which matters
        because this runs inside the writer transaction.
        """
        existing = self._contributions_for(conn, codebase_id, list(removed_freq))
        deltas: dict[str, int] = {}
        for token in set(added_freq) | set(removed_freq):
            added = added_freq.get(token, 0)
            removed = removed_freq.get(token, 0)
            if not removed:
                deltas[token] = added
                continue
            current = existing.get(token, 0)
            deltas[token] = max(current + added - removed, 0) - current
        return {token: delta for token, delta in deltas.items() if delta}

    @staticmethod
    def _contributions_for(
        conn: sqlite3.Connection,
        codebase_id: str,
        tokens: list[str],
    ) -> dict[str, int]:
        """Current contribution for specific tokens, in bounded batches.

        Chunked to stay clear of SQLite's limit on bound parameters, and scoped
        to the tokens asked for rather than the codebase's whole contribution
        table, which can hold hundreds of thousands of rows.
        """
        found: dict[str, int] = {}
        for start in range(0, len(tokens), _CONTRIBUTION_QUERY_BATCH):
            batch = tokens[start : start + _CONTRIBUTION_QUERY_BATCH]
            placeholders = ",".join("?" * len(batch))
            cursor = conn.execute(
                f"SELECT token, doc_freq FROM codebase_contributions "  # noqa: S608
                f"WHERE codebase_id = ? AND token IN ({placeholders})",
                (codebase_id, *batch),
            )
            found.update(cursor.fetchall())
        return found

    @staticmethod
    def _lookup(conn: sqlite3.Connection, tokens: Collection[str]) -> dict[str, tuple[int, int]]:
        """Index and document frequency of each of these tokens that is known.

        A few primary-key reads instead of loading the whole vocabulary.
        """
        found: dict[str, tuple[int, int]] = {}
        ordered = list(tokens)
        for start in range(0, len(ordered), _CONTRIBUTION_QUERY_BATCH):
            batch = ordered[start : start + _CONTRIBUTION_QUERY_BATCH]
            placeholders = ",".join("?" * len(batch))
            rows = conn.execute(
                "SELECT token, idx, doc_freq FROM vocabulary "  # noqa: S608
                f"WHERE token IN ({placeholders})",
                batch,
            )
            found.update((token, (idx, doc_freq)) for token, idx, doc_freq in rows)
        return found

    @staticmethod
    def _orphan_length(conn: sqlite3.Connection, codebase_id: str) -> int:
        """Recover the length of a codebase with contributions but no count.

        That combination means it was maintained incrementally by a release
        whose bare ``UPDATE`` discarded the count. The figure was never written
        and cannot be reconstructed here, so the row established by this call
        starts from this call's delta; only a full re-registration restores it.
        """
        (length,) = conn.execute(
            "SELECT CAST(TOTAL(doc_freq) AS INTEGER) FROM codebase_contributions "
            "WHERE codebase_id = ?",
            (codebase_id,),
        ).fetchone()
        if length:
            logger.warning(
                f"Codebase '{codebase_id}' has vocabulary contributions but no document "
                f"count; its historical count was never recorded and cannot be recovered. "
                f"Re-register the full corpus to restore accurate IDF weighting."
            )
        return int(length)

    @keeps_open
    def update_codebase_incremental(  # noqa: PLR0912, PLR0915
        self,
        codebase_id: str,
        added_tokens: list[set[str]],
        removed_tokens: list[set[str]],
        net_doc_change: int,
    ) -> int:
        """
        Incrementally update a codebase's vocabulary contribution.

        More efficient than full re-registration for small changes. A codebase
        that has never registered is established by its first call rather than
        being ignored, so a caller can maintain its contribution purely
        incrementally without seeding it with ``register_codebase`` first. The
        established count is clamped at zero.

        Uses cross-process file locking to safely coordinate between
        multiple MCP servers sharing the same vocabulary database.

        Args:
            codebase_id: Unique identifier for the codebase
            added_tokens: Token sets from added/modified documents
            removed_tokens: Token sets from removed/modified documents
            net_doc_change: Net change in document count (can be negative)

        Returns:
            Number of new tokens added to vocabulary
        """
        if (
            type(net_doc_change) is not int
            or net_doc_change < -SQLITE_MAX_INTEGER
            or net_doc_change > SQLITE_MAX_INTEGER
        ):
            raise ValueError("net_doc_change must fit in a signed SQLite INTEGER")

        # Calculate doc_freq deltas (outside lock for performance)
        added_freq: Counter[str] = Counter()
        for doc_tokens in added_tokens:
            for token in doc_tokens:
                added_freq[token] += 1

        removed_freq: Counter[str] = Counter()
        for doc_tokens in removed_tokens:
            for token in doc_tokens:
                removed_freq[token] += 1
        if any(
            not isinstance(token, str) or not token for token in chain(added_freq, removed_freq)
        ):
            raise ValueError("incremental tokens must be nonempty strings")
        if any(
            frequency > SQLITE_MAX_INTEGER
            for frequency in chain(added_freq.values(), removed_freq.values())
        ):
            raise ValueError("incremental document frequencies exceed the SQLite INTEGER range")

        new_tokens_count = 0

        # Cross-process file lock for multi-server coordination
        with file_lock(self.db_path, timeout=60.0):
            conn = self._get_conn()
            now = time.time()

            with self._conn_lock:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    self._fill_lengths(conn)
                    current_row = conn.execute(
                        "SELECT doc_count, total_length FROM codebase_doc_counts "
                        "WHERE codebase_id = ?",
                        (codebase_id,),
                    ).fetchone()
                    current_count = current_row[0] if current_row else 0
                    if (
                        type(current_count) is not int
                        or current_count < 0
                        or current_count > SQLITE_MAX_INTEGER
                    ):
                        raise RuntimeError(
                            "stored document count is outside the SQLite INTEGER range"
                        )
                    replacement_count = max(current_count + net_doc_change, 0)
                    if replacement_count > SQLITE_MAX_INTEGER:
                        raise OverflowError(
                            "codebase document count exceeds the SQLite INTEGER range"
                        )
                    self._validate_total_doc_count(conn, codebase_id, replacement_count)

                    # Get current max index (inside transaction for consistency)
                    next_idx = self._get_next_index(conn)

                    # Only the added tokens matter; this runs inside the writer transaction
                    existing_tokens = self._lookup(conn, added_freq)

                    # Add new tokens to vocabulary
                    for token in added_freq:
                        if token not in existing_tokens:
                            conn.execute(
                                """INSERT INTO vocabulary (token, idx, doc_freq, created_at)
                                VALUES (?, ?, 0, ?)""",
                                (token, next_idx, now),
                            )
                            next_idx += 1
                            new_tokens_count += 1

                    current_length = (
                        current_row[1] if current_row else self._orphan_length(conn, codebase_id)
                    )

                    # One delta per token drives both the global counter and
                    # this codebase's contribution, so the aggregate stays equal
                    # to the sum of the contributions.
                    deltas = self._contribution_deltas(conn, codebase_id, added_freq, removed_freq)

                    for token, delta in deltas.items():
                        # Every positive delta was included in the batched lookup.
                        self._validate_frequency_delta(existing_tokens.get(token, (0, 0))[1], delta)
                        # Floored at zero as a backstop. The delta above is what
                        # keeps this honest, but a document frequency counts
                        # documents and can never be negative, and query
                        # weighting is log((total + 1) / (df + 1)) + 1: df == -1
                        # divides by zero and anything lower takes the log of a
                        # negative number, raising out of vectorize_query. That
                        # is the search path of every codebase sharing this
                        # database, so a value that slipped through would take
                        # searching down for all of them.
                        conn.execute(
                            "UPDATE vocabulary SET doc_freq = MAX(doc_freq + ?, 0) WHERE token = ?",
                            (delta, token),
                        )
                        conn.execute(
                            """
                            INSERT INTO codebase_contributions (codebase_id, token, doc_freq)
                            VALUES (?, ?, ?)
                            ON CONFLICT(codebase_id, token) DO UPDATE SET doc_freq = doc_freq + ?
                            """,
                            (codebase_id, token, delta, delta),
                        )

                        # Only a removal can have settled at zero. Use the full
                        # primary key instead of scanning every token on each edit.
                        if delta < 0:
                            conn.execute(
                                "DELETE FROM codebase_contributions "
                                "WHERE codebase_id = ? AND token = ? AND doc_freq <= 0",
                                (codebase_id, token),
                            )

                    total_length = max(
                        0, min(current_length + sum(deltas.values()), SQLITE_MAX_INTEGER)
                    )
                    conn.execute(
                        """
                        INSERT INTO codebase_doc_counts
                            (codebase_id, doc_count, last_updated, total_length, length_updated)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(codebase_id) DO UPDATE
                        SET doc_count = excluded.doc_count, last_updated = excluded.last_updated,
                            total_length = excluded.total_length,
                            length_updated = excluded.length_updated
                        """,
                        (codebase_id, replacement_count, now, total_length, now),
                    )

                    conn.commit()
                except sqlite3.IntegrityError as e:
                    conn.rollback()
                    logger.error(f"Integrity error updating codebase {codebase_id}: {e}")
                    raise
                except sqlite3.OperationalError as e:
                    conn.rollback()
                    error_msg = str(e).lower()
                    if "locked" in error_msg or "busy" in error_msg:
                        logger.warning(f"Database locked during incremental update: {e}")
                    logger.error(f"Operational error updating codebase {codebase_id}: {e}")
                    raise
                except sqlite3.Error as e:
                    conn.rollback()
                    logger.error(f"SQLite error updating codebase {codebase_id}: {e}")
                    raise
                except BaseException:
                    conn.rollback()
                    raise

        self._invalidate_cache()
        return new_tokens_count

    @keeps_open
    def vectorize_document(
        self, text: str, *, bm25_k1: float | None = None, bm25_b: float | None = None
    ) -> SparseVector:
        """
        Create the sparse vector of a document, with BM25 weights but no IDF.

        IMPORTANT: Call register_codebase() BEFORE vectorizing documents to ensure
        all tokens are in the vocabulary. Tokens not in vocabulary are ignored.

        Weights cover term frequency and document length, relative to the
        average over every registered codebase. IDF is applied at query time.

        Args:
            text: Document text to vectorize
            bm25_k1: Override of this vocabulary's term saturation
            bm25_b: Override of this vocabulary's length normalization

        Returns:
            SparseVector with BM25 weights (empty if no tokens match vocabulary)
        """
        k1 = finite_number("bm25_k1", self.bm25_k1 if bm25_k1 is None else bm25_k1)
        b = finite_number("bm25_b", self.bm25_b if bm25_b is None else bm25_b, maximum=1)
        counts = Counter(self.tokenize(text))
        if not counts:
            return SparseVector(indices=[], values=[])

        # The fuzzy cache may predate a registration by another process. Never
        # omit new dimensions from a document that will be stored persistently.
        conn = self._get_conn()
        with _read_snapshot(conn):
            found = self._lookup(conn, counts)
            average = average_document_length(conn) if b and k1 and found else 0.0
        return SparseVector.from_weights(
            {
                idx: bm25_weight(counts[token], len(counts), average, k1, b)
                for token, (idx, _) in found.items()
            }
        )

    @keeps_open
    def vectorize_query(
        self,
        query: str,
        fuzzy: bool = True,
        fuzzy_threshold: float = 0.75,
    ) -> SparseVector:
        """
        Create IDF-only sparse vector for a query.

        Query vectors use IDF weights computed from global corpus statistics.
        This enables comparable scoring across all indexed codebases.

        A query token found in the vocabulary is used as is, even when no
        stored document contains it any more. With fuzzy enabled, any other
        token that may be misspelt (see correctable_tokens) is matched to the
        closest token that stored documents contain (see _find_fuzzy_match),
        and its weight is discounted by the similarity.

        Args:
            query: Query text
            fuzzy: Whether to use fuzzy matching for unknown tokens
            fuzzy_threshold: Minimum similarity for fuzzy matches (0-1)

        Returns:
            SparseVector with IDF weights
        """
        tokens = set(self.tokenize(query))
        if not tokens:
            return SparseVector(indices=[], values=[])

        conn = self._get_conn()
        with _read_snapshot(conn):
            known = self._lookup(conn, tokens)
            total = _total_documents(conn) if known else 0

        def idf(doc_freq: int) -> float:
            # Historical databases can have contributions with no document count.
            return math.log((max(total, doc_freq) + 1) / (doc_freq + 1)) + 1

        if not fuzzy or not correctable_tokens(query, tokens, known):
            return SparseVector.from_weights({idx: idf(freq) for idx, freq in known.values()})

        # A writer may have committed since the indexed lookup. Use the same
        # full snapshot for exact terms, possible corrections and their IDF.
        vocab, frequencies, total = self._snapshot(conn)
        weights = {vocab[token]: idf(frequencies[token]) for token in tokens if token in vocab}
        candidates = self._fuzzy_candidates(vocab, frequencies)
        for token in correctable_tokens(query, tokens, vocab):
            match, similarity = candidates.best_match(token, fuzzy_threshold)
            if match is not None:
                # Discounted by match quality; an exact match keeps its full weight
                weight = idf(frequencies[match]) * similarity
                weights[vocab[match]] = max(weight, weights.get(vocab[match], 0.0))
        return SparseVector.from_weights(weights)

    def _fuzzy_candidates(
        self,
        vocab: dict[str, int],
        doc_freq: dict[str, int],
    ) -> FuzzyCandidateIndex:
        """Return the fuzzy-match candidates for one vocab/doc_freq snapshot.

        Candidates are the vocabulary tokens with a positive aggregate document
        frequency, in vocabulary iteration order. Token IDs are append-only, so
        a token that no stored document contains any more stays in the
        vocabulary with doc_freq 0; matching a query to it would add a
        dimension that matches nothing.

        The index is built on the first fuzzy lookup for a snapshot and reused
        while the same vocab and doc_freq objects are in use. It is published
        under _cache_lock only while both objects are still the current caches,
        so it is cleared with them and never outlives or mixes snapshots.
        """
        with self._cache_lock:
            cached = self._fuzzy_index_cache
            if cached is not None and cached[0] is vocab and cached[1] is doc_freq:
                return cached[2]
            index = FuzzyCandidateIndex(token for token in vocab if doc_freq.get(token, 0) > 0)
            if self._vocab_cache is vocab and self._doc_freq_cache is doc_freq:
                self._fuzzy_index_cache = (vocab, doc_freq, index)
            return index

    def _find_fuzzy_match(
        self,
        token: str,
        vocab: dict[str, int],
        doc_freq: dict[str, int],
        threshold: float = 0.75,
    ) -> tuple[str | None, float]:
        """
        Find the closest live vocabulary token (see FuzzyCandidateIndex.best_match).

        Only tokens with doc_freq > 0 are candidates, and ties go to the
        candidate that comes first in vocab's iteration order.

        Args:
            token: Token to match
            vocab: Vocabulary snapshot (token -> index)
            doc_freq: Document frequency snapshot (token -> count)
            threshold: Minimum similarity threshold (0-1)

        Returns:
            Tuple of (best_match, similarity) or (None, 0.0) if no match
        """
        return self._fuzzy_candidates(vocab, doc_freq).best_match(token, threshold)

    @keeps_open
    def get_codebase_ids(self) -> list[str]:
        """Get every ID holding either a document count or token contribution."""
        conn = self._get_conn()
        cursor = conn.execute(
            """
            SELECT codebase_id FROM codebase_doc_counts
            UNION
            SELECT codebase_id FROM codebase_contributions
            """
        )
        return [row[0] for row in cursor.fetchall()]

    @keeps_open
    def rebuild_aggregate_doc_frequencies(self) -> None:
        """Make every global frequency and length equal the sum of codebase contributions.

        This repairs historical residue that is not attributable to any current
        contribution. Vocabulary token IDs remain untouched, so persisted sparse
        vectors remain valid.
        """
        with file_lock(self.db_path, timeout=60.0):
            conn = self._get_conn()
            with self._conn_lock:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute("DROP TABLE IF EXISTS temp.aggregate_doc_freq")
                    conn.execute(
                        """
                        CREATE TEMP TABLE aggregate_doc_freq (
                            token TEXT PRIMARY KEY,
                            doc_freq INTEGER NOT NULL
                        ) WITHOUT ROWID
                        """
                    )
                    conn.execute(
                        """
                        INSERT INTO aggregate_doc_freq (token, doc_freq)
                        SELECT token, SUM(doc_freq)
                        FROM codebase_contributions
                        GROUP BY token
                        """
                    )
                    conn.execute(
                        """
                        UPDATE vocabulary
                        SET doc_freq = COALESCE(
                            (SELECT doc_freq FROM aggregate_doc_freq
                             WHERE aggregate_doc_freq.token = vocabulary.token),
                            0
                        )
                        """
                    )
                    conn.execute("DROP TABLE temp.aggregate_doc_freq")
                    self._fill_lengths(conn, recompute=True)
                    conn.commit()
                except BaseException:
                    conn.rollback()
                    raise
        self._invalidate_cache()

    @keeps_open
    def get_codebase_stats(self, codebase_id: str) -> dict[str, Any] | None:
        """Get statistics for a specific codebase."""
        conn = self._get_conn()
        cursor = conn.execute(
            """
            SELECT doc_count, last_updated,
                   (SELECT COUNT(*) FROM codebase_contributions
                    WHERE codebase_id = counts.codebase_id)
            FROM codebase_doc_counts AS counts WHERE codebase_id = ?
            """,
            (codebase_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        return {
            "codebase_id": codebase_id,
            "doc_count": row[0],
            "token_count": row[2],
            "last_updated": row[1],
        }

    @keeps_open
    def stats(self) -> dict[str, Any]:
        """Get global vocabulary statistics."""
        conn = self._get_conn()
        vocab_size, codebase_count, total = conn.execute(
            """
            SELECT (SELECT COUNT(*) FROM vocabulary), COUNT(*), COALESCE(SUM(doc_count), 0)
            FROM codebase_doc_counts
            """
        ).fetchone()

        return {
            "vocab_size": vocab_size,
            "total_docs": total,
            "codebase_count": codebase_count,
            "db_path": str(self.db_path),
        }
