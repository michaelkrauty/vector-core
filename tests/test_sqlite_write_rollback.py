import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from vector_core.errors import DatabaseError
from vector_core.facts.database import FactStore
from vector_core.facts.models import DuplicateFactError, FactSource, SourceType
from vector_core.glossary.store import GlossaryStore
from vector_core.storage.hash_registry import HashRegistry
from vector_core.utils.sqlite import ThreadSafeSQLiteStore

CASES = [
    ("fact", "create"),
    ("fact", "update"),
    ("fact", "delete"),
    ("fact", "add_source"),
    ("fact", "update_source_status"),
    ("glossary", "create"),
    ("glossary", "update"),
    ("glossary", "delete"),
    ("registry", "register"),
    ("registry", "update_path"),
    ("registry", "update_status"),
    ("registry", "mark_verified"),
    ("registry", "delete"),
]


def prepare(path: Path, kind: str, method: str) -> tuple[ThreadSafeSQLiteStore, Callable[[], Any]]:
    if kind == "fact":
        facts = FactStore(path)
        source = FactSource(source_type=SourceType.DOCUMENT, content_hash="source")
        fact = facts.create("existing", "rel", "object", source=source)
        actions = {
            "create": lambda: facts.create("new", "rel", "object"),
            "update": lambda: facts.update(fact.id, context="new"),
            "delete": lambda: facts.delete(fact.id),
            "add_source": lambda: facts.add_source(
                fact.id, FactSource(source_type=SourceType.MANUAL)
            ),
            "update_source_status": lambda: facts.update_source_status(content_hash="source"),
        }
        return facts, actions[method]
    if kind == "glossary":
        glossary = GlossaryStore(path)
        entry = glossary.create("existing", "expansion", "definition")
        actions = {
            "create": lambda: glossary.create("new", "expansion", "definition"),
            "update": lambda: glossary.update(entry.id, definition="new"),
            "delete": lambda: glossary.delete(entry.id),
        }
        return glossary, actions[method]
    registry = HashRegistry(path)
    registry.register("existing", uuid4(), "path", "note")
    actions = {
        "register": lambda: registry.register("new", uuid4(), "path", "note"),
        "update_path": lambda: registry.update_path("existing", "new"),
        "update_status": lambda: registry.update_status("existing", "deleted"),
        "mark_verified": lambda: registry.mark_verified("existing"),
        "delete": lambda: registry.delete("existing"),
    }
    return registry, actions[method]


def snapshot(conn: sqlite3.Connection, kind: str) -> dict[str, list[tuple]]:
    tables = {
        "fact": ("facts", "fact_sources", "entity_adjacency"),
        "glossary": ("glossary_entries", "glossary_aliases"),
        "registry": ("hash_registry",),
    }
    return {
        table: conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
        for table in tables[kind]
    }


@pytest.mark.parametrize(("kind", "method"), CASES, ids=[f"{k}-{m}" for k, m in CASES])
def test_lock_timeout_leaves_connection_usable(tmp_path: Path, kind: str, method: str) -> None:
    path = tmp_path / "store.db"
    store, action = prepare(path, kind, method)
    conn = store._get_conn()
    conn.execute("PRAGMA busy_timeout=2")
    conn.execute("CREATE TABLE peer_write (value TEXT)")
    before = snapshot(conn, kind)
    try:
        with sqlite3.connect(path) as other:
            other.execute("BEGIN IMMEDIATE")
            with pytest.raises((sqlite3.OperationalError, DatabaseError)):
                action()
            assert not conn.in_transaction
            assert snapshot(conn, kind) == before
            other.execute("INSERT INTO peer_write VALUES ('committed')")
            other.commit()
            assert conn.execute("SELECT value FROM peer_write").fetchall() == [("committed",)]
            assert action() is not False
    finally:
        store.close()


@pytest.mark.parametrize("kind", ["fact", "glossary", "registry"])
def test_mid_write_failure_rolls_back(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "store.db"
    store, action = prepare(path, kind, "register" if kind == "registry" else "create")
    conn = store._get_conn()
    before = snapshot(conn, kind)
    table = {
        "fact": "entity_adjacency",
        "glossary": "glossary_entries",
        "registry": "hash_registry",
    }[kind]
    conn.execute("CREATE TABLE trigger_effect (value TEXT)")
    conn.execute(
        f"CREATE TRIGGER fail_insert AFTER INSERT ON {table} BEGIN "
        "INSERT INTO trigger_effect VALUES ('partial'); SELECT RAISE(FAIL, 'failure'); END"
    )
    try:
        with pytest.raises((sqlite3.IntegrityError, DuplicateFactError)):
            action()
        assert not conn.in_transaction
        assert snapshot(conn, kind) == before
        assert conn.execute("SELECT * FROM trigger_effect").fetchall() == []
        conn.execute("DROP TRIGGER fail_insert")
        with sqlite3.connect(path) as other:
            other.execute("INSERT INTO trigger_effect VALUES ('peer')")
        assert action() is not False
    finally:
        store.close()
