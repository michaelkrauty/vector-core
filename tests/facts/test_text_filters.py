import random
import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest

from vector_core.facts.database import FactStore
from vector_core.facts.models import compute_spo_hash


@pytest.mark.parametrize(
    ("stored", "searched"),
    [("straße", "STRAẞE"), ("école", "ÉCOLE"), ("москва", "МОСКВА"), ("αθήνα", "ΑΘΉΝΑ")],
)
def test_unicode_filters(tmp_path: Path, stored: str, searched: str) -> None:
    store = FactStore(tmp_path / "facts.db")
    try:
        fact = store.create(stored, stored, stored, subject_type=stored, object_type=stored)
        for kwargs in (
            {"subject": searched},
            {"object_value": searched},
            {"predicate": searched},
            {"subject_type": searched},
            {"object_type": searched},
        ):
            assert [f.id for f in store.query(**kwargs)] == [fact.id]
        for field in ("predicate", "subject_type", "object_type"):
            assert [f.id for f in store.list_summaries(**{field: searched})] == [fact.id]
    finally:
        store.close()


def test_delete_uses_fact_adjacency_index_after_upgrade(tmp_path: Path) -> None:
    path = tmp_path / "facts.db"
    store = FactStore(path)
    store.close()
    with sqlite3.connect(path) as conn:
        conn.execute("DROP INDEX idx_adjacency_fact")
    store = FactStore(path)
    try:
        plan = (
            store._get_conn()
            .execute("EXPLAIN QUERY PLAN DELETE FROM entity_adjacency WHERE fact_id = ?", ("id",))
            .fetchall()
        )
        assert any("idx_adjacency_fact" in row[3] for row in plan)
    finally:
        store.close()


def test_ascii_filters_match_lowercase_reference(tmp_path: Path) -> None:
    rng = random.Random(3107)
    store = FactStore(tmp_path / "facts.db")
    values = ["Alpha", "beta", "A%B", "A_B", "aXb"]
    types = ["Person", "THING", "type_1"]
    try:
        facts = []
        for i in range(80):
            fact = store.create(
                rng.choice(values),
                rng.choice(values),
                f"{rng.choice(values)}-{i}",
                subject_type=rng.choice(types),
                object_type=rng.choice(types),
            )
            store._get_conn().execute(
                "UPDATE facts SET modified = ? WHERE id = ?",
                (f"2024-01-01T00:{i // 60:02}:{i % 60:02}", str(fact.id)),
            )
            facts.append(fact)
        store._get_conn().commit()
        facts.reverse()
        for field, pool in (
            ("subject", values),
            ("predicate", values),
            ("object_value", [f.object_value for f in facts[:8]]),
            ("subject_type", types),
            ("object_type", types),
        ):
            for wanted in pool:
                expected = [f.id for f in facts if getattr(f, field).lower() == wanted.lower()]
                for limit in (1, 4, 100):
                    assert [
                        f.id for f in store.query(**{field: wanted.swapcase()}, limit=limit)
                    ] == expected[:limit]
                    if field in {"predicate", "subject_type", "object_type"}:
                        assert [
                            f.id
                            for f in store.list_summaries(**{field: wanted.swapcase()}, limit=limit)
                        ] == expected[:limit]
    finally:
        store.close()


LEGACY_SCHEMA = """
CREATE TABLE facts (
    id TEXT PRIMARY KEY, subject TEXT NOT NULL, subject_type TEXT NOT NULL,
    predicate TEXT NOT NULL, object TEXT NOT NULL, object_type TEXT NOT NULL,
    context TEXT, confidence REAL NOT NULL DEFAULT 1.0, valid_from TEXT, valid_to TEXT,
    spo_hash TEXT UNIQUE NOT NULL, created TEXT NOT NULL, modified TEXT NOT NULL
);
CREATE TABLE fact_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id TEXT NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
    source_type TEXT NOT NULL, source_id TEXT, source_path TEXT, content_hash TEXT, location TEXT,
    status TEXT NOT NULL DEFAULT 'active', extracted_at TEXT, verified_at TEXT
);
CREATE TABLE entity_adjacency (
    entity_name TEXT NOT NULL, entity_type TEXT NOT NULL,
    fact_id TEXT NOT NULL REFERENCES facts(id) ON DELETE CASCADE, role TEXT NOT NULL,
    PRIMARY KEY (entity_name, entity_type, fact_id, role)
);
CREATE INDEX idx_facts_subject ON facts(subject);
CREATE INDEX idx_facts_object ON facts(object);
CREATE INDEX idx_facts_predicate ON facts(predicate);
CREATE INDEX idx_facts_subject_type ON facts(subject_type);
CREATE INDEX idx_facts_object_type ON facts(object_type);
CREATE INDEX idx_facts_confidence ON facts(confidence);
CREATE INDEX idx_facts_valid_from ON facts(valid_from);
CREATE INDEX idx_facts_spo_hash ON facts(spo_hash);
CREATE INDEX idx_sources_fact ON fact_sources(fact_id);
CREATE INDEX idx_sources_hash ON fact_sources(content_hash);
CREATE INDEX idx_sources_status ON fact_sources(status);
CREATE INDEX idx_sources_type_id ON fact_sources(source_type, source_id);
CREATE INDEX idx_adjacency_entity ON entity_adjacency(entity_name, entity_type);
"""


def test_v114_database_upgrade_preserves_data_and_filters(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    records = [
        ("école", "ÉDUCATION", "москва", "lieu", "ГОРОД"),
        ("straße", "route", "alpha", "LIEU", "thing"),
    ]
    ids = [uuid4() for _ in records]
    with sqlite3.connect(path) as conn:
        conn.executescript(LEGACY_SCHEMA)
        for i, ((subject, predicate, obj, subject_type, object_type), fact_id) in enumerate(
            zip(records, ids, strict=True)
        ):
            stamp = f"2024-01-01T00:00:0{i}+00:00"
            conn.execute(
                "INSERT INTO facts (id, subject, subject_type, predicate, object, object_type, "
                "spo_hash, created, modified) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(fact_id),
                    subject,
                    subject_type,
                    predicate,
                    obj,
                    object_type,
                    compute_spo_hash(subject, subject_type, predicate, obj, object_type),
                    stamp,
                    stamp,
                ),
            )
            conn.executemany(
                "INSERT INTO entity_adjacency VALUES (?, ?, ?, ?)",
                [
                    (subject.lower(), subject_type.lower(), str(fact_id), "subject"),
                    (obj.lower(), object_type.lower(), str(fact_id), "object"),
                ],
            )
    store = FactStore(path)
    try:
        assert [f.id for f in store.query(limit=10)] == ids[::-1]
        for field, wanted, expected in [
            ("subject", "ÉCOLE", ids[0]),
            ("object_value", "МОСКВА", ids[0]),
            ("subject_type", "LIEU", ids[::-1]),
            ("object_type", "город", ids[0]),
            ("predicate", "éducation", ids[0]),
        ]:
            assert [f.id for f in store.query(**{field: wanted})] == (
                expected if isinstance(expected, list) else [expected]
            )
            if field in {"subject_type", "object_type", "predicate"}:
                if field == "subject_type":
                    assert [f.id for f in store.list_summaries(**{field: wanted})] == ids[::-1]
                else:
                    assert [f.id for f in store.list_summaries(**{field: wanted})] == [expected]
        plan = (
            store._get_conn()
            .execute(
                "EXPLAIN QUERY PLAN DELETE FROM entity_adjacency WHERE fact_id = ?", (str(ids[0]),)
            )
            .fetchall()
        )
        assert any("idx_adjacency_fact" in row[3] for row in plan)
    finally:
        store.close()
