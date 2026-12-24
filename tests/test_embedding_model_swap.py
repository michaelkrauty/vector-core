"""Document identity, request options and cache reuse across embedding swaps."""

import hashlib
import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split

from vector_core.embeddings.cache import EmbeddingCache
from vector_core.embeddings.client import EmbeddingClient, EmbeddingServiceError
from vector_core.embeddings.identity import EmbeddingIdentity


def make_client(tmp_path: Path, **kwargs: Any) -> EmbeddingClient:
    return EmbeddingClient(
        **{
            "base_url": "http://example.invalid",
            "model": "model",
            "dim": 2,
            "profile": "raw",
            "global_concurrency": 0,
            "cache_path": tmp_path / "cache.db",
            "limiter_dir": tmp_path,
            **kwargs,
        }
    )


class Backend:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        inputs = json.loads(request.content)["input"]
        data = [{"index": i, "embedding": [1.0, 2.0]} for i in range(len(inputs))]
        return httpx.Response(200, json={"data": data})

    @property
    def bodies(self) -> list[dict]:
        return [json.loads(request.content) for request in self.requests]


async def attach(client: EmbeddingClient, handler: Any) -> None:
    """Replace only the transport, keeping the headers and auth the client configured."""
    http = await client._get_client()
    http._transport = httpx.MockTransport(handler)
    http._mounts = {}


@pytest.fixture
def tokenizer_path(tmp_path: Path) -> Path:
    """One token per character."""
    vocab = {"[UNK]": 0, **{chr(i): i for i in range(32, 127)}}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Split("", "isolated")
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return path


BASE = EmbeddingIdentity("model", "ns", "http://example.invalid", 3)


def test_legacy_fingerprint_is_unchanged() -> None:
    legacy = {
        "model": "model",
        "namespace": "ns",
        "endpoint": "http://example.invalid",
        "dimension": 3,
        "preprocessing": "complete-input-fragments-v5",
        "max_text_chars": None,
        "profile": "raw",
        "query_prefix": "",
        "document_prefix": "",
        "max_input_bytes": 0,
        "max_input_tokens": None,
        "tokenizer_fingerprint": None,
        "tokenizer_add_special_tokens": True,
        "reserved_tokens": 0,
    }
    assert BASE.to_dict() == legacy
    encoded = json.dumps(legacy, sort_keys=True, separators=(",", ":"))
    assert BASE.fingerprint == hashlib.sha256(encoded.encode()).hexdigest()


def test_endpoint_is_part_of_the_document_space_without_a_namespace() -> None:
    base = replace(BASE, namespace=None)
    for change in ({"endpoint": "http://other.invalid"}, {"endpoint_auth_fingerprint": "a" * 64}):
        assert not replace(base, **change).matches_document_space(base)
    assert replace(base, query_prefix="q: ").matches_document_space(base)


def test_document_fingerprint_ignores_query_and_serving_changes() -> None:
    for change in (
        {"query_prefix": "q: "},
        {"query_suffix": "?"},
        {"query_request_instruction": ""},
        {"profile": "qwen3"},
        {"endpoint": "http://other.invalid"},
        {"endpoint_auth_fingerprint": "a" * 64},
    ):
        other = replace(BASE, **change)
        assert other.fingerprint != BASE.fingerprint
        assert other.document_fingerprint == BASE.document_fingerprint
        assert other.matches_document_space(BASE)
        assert EmbeddingIdentity.from_dict(other.to_dict()) == other
    ids = replace(
        BASE,
        input_encoding="token_ids",
        tokenizer_fingerprint="a" * 64,
        tokenizer_implementation="tokenizers",
        tokenizer_version="1",
    )
    assert ids.matches_document_space(replace(ids, tokenizer_version="2"))
    assert not ids.matches_document_space(BASE)


@pytest.mark.parametrize(
    "change",
    [
        {"model": "other"},
        {"namespace": "other"},
        {"dimension": 4},
        {"preprocessing": "other"},
        {"document_prefix": "d: "},
        {"document_suffix": "."},
        {"document_request_instruction": "i"},
        {"dimensions_param": 3},
        {"max_text_chars": 9},
        {"max_input_bytes": 9},
        {"max_input_tokens": 9},
        {"reserved_tokens": 1},
        {"tokenizer_fingerprint": "x"},
        {"tokenizer_add_special_tokens": False},
    ],
)
def test_document_fingerprint_tracks_document_changes(change: dict) -> None:
    assert not replace(BASE, **change).matches_document_space(BASE)


@pytest.mark.parametrize(
    "change",
    [
        {"query_suffix": None},
        {"document_suffix": 1},
        {"query_request_instruction": 1},
        {"document_request_instruction": 1},
        {"dimensions_param": 0},
        {"dimensions_param": True},
    ],
)
def test_identity_rejects_invalid_options(change: dict) -> None:
    with pytest.raises(ValueError):
        replace(BASE, **change)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://host:1", "http://host:1"),
        ("http://host:1/v1", "http://host:1"),
        ("http://host:1/v1/", "http://host:1"),
        ("http://host/api/v1/", "http://host/api"),
        ("http://host/xv1", "http://host/xv1"),
        ("http://v1", "http://v1"),
    ],
)
def test_base_url_normalization(tmp_path: Path, url: str, expected: str) -> None:
    assert make_client(tmp_path, base_url=url).base_url == expected


async def test_request_fields_follow_role(tmp_path: Path) -> None:
    backend = Backend()
    async with make_client(
        tmp_path,
        query_suffix="?",
        document_suffix=".",
        query_request_instruction="find",
        document_request_instruction="store",
        dimensions_param=2,
        batch_size=1,
    ) as client:
        await attach(client, backend)
        await client.embed_batch(["a"], role="query")
        await client.embed_all(["b", "c"])
    by_input = {body["input"][0]: body for body in backend.bodies}
    assert {text: body["instruction"] for text, body in by_input.items()} == {
        "a?": "find",
        "b.": "store",
        "c.": "store",
    }
    assert all(body["dimensions"] == 2 for body in backend.bodies)


async def test_request_budget_includes_instruction(tmp_path: Path) -> None:
    backend = Backend()
    async with make_client(
        tmp_path, query_request_instruction="i" * 200, max_request_bytes=330
    ) as client:
        await attach(client, backend)
        await client.embed_batch(["x" * 40, "y" * 40], role="query")
    assert len(backend.requests) == 2
    assert all(len(request.content) <= 330 for request in backend.requests)


async def test_default_request_body_is_unchanged(tmp_path: Path) -> None:
    backend = Backend()
    async with make_client(tmp_path) as client:
        await attach(client, backend)
        await client.embed_single("x")
    assert backend.bodies == [{"input": ["x"], "model": "model", "encoding_format": "float"}]
    assert "Authorization" not in backend.requests[0].headers


@pytest.mark.parametrize("userinfo", ["", "user:pass@"])
async def test_api_key_is_sent_but_not_part_of_identity(tmp_path: Path, userinfo: str) -> None:
    backend = Backend()
    url = f"http://{userinfo}example.invalid"
    async with make_client(tmp_path, base_url=url, api_key="top-secret") as client:
        await attach(client, backend)
        identity = await client.resolve_identity()
    assert backend.requests[0].headers["Authorization"] == "Bearer top-secret"
    serialized = json.dumps(identity.to_dict())
    assert "top-secret" not in serialized and "pass" not in serialized
    fingerprints = {
        make_client(tmp_path, base_url=url, api_key=key).configured_identity().fingerprint
        for key in ("", "top-secret", "other")
    }
    assert fingerprints == {identity.fingerprint}
    assert EmbeddingIdentity.from_dict(identity.to_dict()) == identity


@pytest.mark.parametrize("encoding", ["text", "token_ids"])
@pytest.mark.parametrize(
    "limits",
    [
        {"max_input_tokens": 12, "reserved_tokens": 1},
        {"max_text_chars": 11},
        {"max_input_bytes": 11},
    ],
)
def test_split_accounts_for_prefix_and_suffix(
    tmp_path: Path, tokenizer_path: Path, limits: dict, encoding: Any
) -> None:
    client = make_client(
        tmp_path,
        document_prefix="<p>",
        document_suffix="</p>",
        tokenizer_path=tokenizer_path,
        input_encoding=encoding,
        **limits,
    )
    text = "the quick brown fox jumps over it"
    spans = client.split_text(text)
    assert "".join(span.text for span in spans) == text
    assert max(len(span.text) for span in spans) == 4
    prepared = client._prepare_texts([span.text for span in spans], role="document")
    assert all(p.startswith("<p>") and p.endswith("</p>") and len(p) <= 11 for p in prepared)
    client.document_suffix = "x" * 20
    with pytest.raises(ValueError):
        client.split_text(text)


@pytest.mark.parametrize(
    ("header", "expected"),
    [("7", 7.0), ("500", 60.0), ("-3", 0.0), ("nan", 0.0), ("Wed, 21 Oct 2015", 0.0), (None, 0.0)],
)
async def test_429_honors_retry_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, header: str | None, expected: float
) -> None:
    now = 100.0
    backend = Backend()
    limited = False

    async def sleep(delay: float) -> None:
        nonlocal now
        now += delay

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal limited
        if not limited:
            limited = True
            return httpx.Response(429, headers={"Retry-After": header} if header else {})
        return backend(request)

    async with make_client(tmp_path, document_retry_timeout=60) as client:
        await attach(client, respond)
        with monkeypatch.context() as patch:
            patch.setattr("vector_core.utils.retry.asyncio.sleep", sleep)
            patch.setattr("vector_core.embeddings.client.time.monotonic", lambda: now)
            assert await client.embed_single("x") == [1.0, 2.0]
    assert now - 100.0 == max(1.0, expected)


async def test_discover_model_info(tmp_path: Path) -> None:
    health = httpx.Response(404)

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return health
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "model"}, {"id": "other"}]})

    async with make_client(tmp_path) as client:
        await attach(client, respond)
        assert await client.discover_model_info() == {
            "model": "model",
            "model_available": True,
            "available_models": ["model", "other"],
            "health": None,
        }
        health = httpx.Response(200, json={"status": "ok"})
        client.model = "missing"
        info = await client.discover_model_info()
        assert (info["model_available"], info["health"]) == (False, {"status": "ok"})
        await attach(client, lambda request: httpx.Response(500))
        with pytest.raises(EmbeddingServiceError):
            await client.discover_model_info()


async def test_document_cache_survives_query_and_serving_changes(
    tmp_path: Path, tokenizer_path: Path
) -> None:
    common: dict[str, Any] = {
        "cache_namespace": "ns",
        "tokenizer_path": tokenizer_path,
        "input_encoding": "token_ids",
    }
    changes: list[tuple[dict[str, Any], bool]] = [
        ({}, False),
        ({}, True),
        ({"query_prefix": "q: "}, True),
        ({"query_request_instruction": "find"}, True),
        ({"base_url": "http://other.invalid/v1"}, True),
        ({"document_prefix": "d: "}, False),
        ({"document_request_instruction": "store"}, False),
        ({"cache_namespace": "other"}, False),
    ]
    for change, hit in changes:
        backend = Backend()
        async with make_client(tmp_path, **{**common, **change}) as client:
            await attach(client, backend)
            client.tokenizer_version = f"version of {change}"
            await client.embed_all(["text"])
        assert (not backend.requests) is hit, change
    cache = EmbeddingCache(tmp_path / "cache.db")
    assert cache.stats()["by_namespace"] == [
        {"namespace": "ns", "dim": 2, "entries": 3},
        {"namespace": "other", "dim": 2, "entries": 1},
    ]
    cache.close()


def test_query_cache_key_tracks_query_instruction(tmp_path: Path) -> None:
    keys = {
        make_client(
            tmp_path, cache_namespace="ns", query_request_instruction=instruction
        )._persistent_cache_key("x", role="query")
        for instruction in (None, "", "find")
    }
    assert len(keys) == 3


def test_cache_namespace_migration_and_deletion(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE embedding_cache_v2 (cache_key TEXT PRIMARY KEY, embedding BLOB NOT NULL,"
        " dim INTEGER NOT NULL, created_at TEXT NOT NULL, accessed_at TEXT NOT NULL)"
    )
    conn.execute("INSERT INTO embedding_cache_v2 VALUES ('old', zeroblob(8), 2, '', '')")
    conn.commit()
    conn.close()

    EmbeddingCache(path).close()
    cache = EmbeddingCache(path)  # Migrating again is harmless.
    assert cache.get_many(["old"], expected_dim=2) == {"old": [0.0, 0.0]}
    cache.set_many({"a": [1.0, 2.0], "b": [1.0, 2.0]}, expected_dim=2, namespace="ns")
    cache.set("legacy", [1.0], namespace="ns")
    stats = cache.stats()
    assert stats["entries"] == 4
    assert stats["db_size_bytes"] > 0
    assert stats["by_namespace"] == [
        {"namespace": "", "dim": 2, "entries": 1},
        {"namespace": "ns", "dim": 1, "entries": 1},
        {"namespace": "ns", "dim": 2, "entries": 2},
    ]
    assert cache.delete_by_namespace("ns") == 3
    assert cache.delete_by_namespace("ns") == 0
    assert cache.clear_all() == 1
    assert cache.stats()["entries"] == 0
    cache.close()
