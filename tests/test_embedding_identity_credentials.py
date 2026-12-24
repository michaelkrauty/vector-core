"""Embedding identities must not persist HTTP Basic credentials."""

import asyncio
import base64
import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from vector_core.embeddings.client import EmbeddingClient, EmbeddingInputRejectedError
from vector_core.embeddings.identity import EmbeddingIdentity
from vector_core.errors import CircuitBreakerOpenError, EmbeddingServiceError
from vector_core.settings import settings
from vector_core.storage.embedding_migration import ensure_embedding_collection
from vector_core.storage.qdrant import QdrantStorage


@pytest.mark.parametrize(
    ("userinfo", "host"),
    [
        ("private-user:private-password", "example.invalid:8080"),
        ("private%40user:private%2Fpassword", "example.invalid:8080"),
        ("private-user:private-password", "[::1]:8080"),
        ("private-user", "example.invalid:8080"),
    ],
)
def test_identity_strips_userinfo_and_roundtrips(userinfo: str, host: str) -> None:
    identity = EmbeddingIdentity("model", "revision", f"http://{userinfo}@{host}/api/", 3)
    serialized = json.dumps(identity.to_dict())
    assert identity.endpoint == f"http://{host}/api"
    for credential in userinfo.split(":"):
        assert credential not in serialized
        assert unquote(credential) not in serialized
    assert identity.endpoint_auth_fingerprint is not None
    restored = EmbeddingIdentity.from_dict(identity.to_dict())
    assert restored == identity
    assert restored.fingerprint == identity.fingerprint


def test_credentials_remain_distinct_embedding_spaces() -> None:
    identities = [
        EmbeddingIdentity("model", "revision", f"http://{userinfo}example.invalid", 3)
        for userinfo in (
            "",
            "private-user:secret-one@",
            "private-user:secret-two@",
            "other:secret-one@",
        )
    ]
    assert len({identity.endpoint for identity in identities}) == 1
    assert len({identity.fingerprint for identity in identities}) == len(identities)
    assert "endpoint_auth_fingerprint" not in identities[0].to_dict()
    assert EmbeddingIdentity.from_dict(identities[0].to_dict()) == identities[0]


@pytest.mark.parametrize("failure", [401, 422, 500, 503, httpx.ConnectError, httpx.ReadError])
@pytest.mark.parametrize(
    ("base_url", "secret"),
    [
        ("http://user:url-secret@example.invalid", "url-secret"),
        ("http://user:url%2Fsecret@example.invalid", "url/secret"),
        ("http://user:url secret@example.invalid", "url secret"),
        ("http://example.invalid?key=url-secret", "key=url-secret"),
    ],
)
async def test_errors_do_not_show_credentials(
    base_url: str,
    secret: str,
    failure: int | type[httpx.RequestError],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if isinstance(failure, int):
            return httpx.Response(failure, text=f"Not valid: key-secret or {secret}")
        raise failure(f"failed at {request.url}", request=request)

    client = EmbeddingClient(
        base_url=base_url,
        api_key="key-secret",
        model="model",
        dim=3,
        global_concurrency=0,
        query_retry_timeout=0.05,
    )
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr("vector_core.embeddings.client._INITIAL_RETRY_DELAY", 0.01)
    caplog.set_level(logging.DEBUG)
    try:
        for call in (client.embed_single("text", role="query"), client.discover_model_info()):
            with pytest.raises((EmbeddingServiceError, EmbeddingInputRejectedError)) as error:
                await call
            assert "secret" not in f"{error.value} {vars(error.value)}"
        while client._circuit_open_until is None:
            client._record_failure()
        with pytest.raises(CircuitBreakerOpenError, match="example.invalid") as error:
            await client.embed_single("text", role="query")
        assert "secret" not in f"{error.value} {vars(error.value)}"
    finally:
        await client.close()
    ours = [record for record in caplog.records if record.name.startswith("vector_core")]
    assert ours and not any("secret" in record.getMessage() for record in ours)


def test_short_password_leaves_messages_readable() -> None:
    client = EmbeddingClient(
        base_url="http://user:a@example.invalid", api_key="sk-a-long", global_concurrency=0
    )
    assert client._redact("a bad key: sk-a-long") == "<redacted> bad key: <redacted>"


@pytest.mark.parametrize("fingerprint", ["private-user:private-password", "g" * 64, "abc"])
def test_identity_rejects_non_digest_auth_fingerprint(fingerprint: str) -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        EmbeddingIdentity(
            "model", None, "http://example.invalid", 3, endpoint_auth_fingerprint=fingerprint
        )


@pytest.mark.parametrize(
    "userinfo", ["private-user:private-password", "private%40user:private%2Fpassword"]
)
async def test_manifest_is_sanitized_without_changing_http_auth(
    userinfo: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "cache_dir", tmp_path)
    base_url = f"http://{userinfo}@example.invalid/api"
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]})

    async def text_resolver(payload: dict[str, Any]) -> str | None:
        return None

    storage = QdrantStorage(url="http://isolated.invalid", embedding_dim=3)
    storage._client = AsyncQdrantClient(location=":memory:")
    embedder = EmbeddingClient(
        base_url=base_url, model="model", dim=3, cache_namespace="revision", global_concurrency=0
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        embedder._client = http_client
        embedder._client_loop = asyncio.get_running_loop()
        try:
            generation = await ensure_embedding_collection(
                storage, "corpus", embedder, text_resolver
            )
            metadata = await storage.get_metadata(generation.physical_name)
            assert metadata is not None
            serialized = json.dumps(metadata)
            for credential in userinfo.split(":"):
                assert credential not in serialized
                assert unquote(credential) not in serialized
            manifest_identity = metadata["embedding_generation"]["identity"]
            assert EmbeddingIdentity.from_dict(manifest_identity) == generation.identity
            assert embedder.base_url == base_url
            assert len(requests) == 1
            assert requests[0].url.path == "/api/v1/embeddings"
            expected_auth = base64.b64encode(unquote(userinfo).encode()).decode()
            assert requests[0].headers["Authorization"] == f"Basic {expected_auth}"
            assert (
                await ensure_embedding_collection(storage, "corpus", embedder, text_resolver)
                == generation
            )
        finally:
            await embedder.close()
            await storage.close()
