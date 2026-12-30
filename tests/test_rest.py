"""Compare the REST contract to the SDK without opening a connection."""

import json
from datetime import UTC, datetime

import httpx
import pytest
from qdrant_client import AsyncQdrantClient as SDK
from qdrant_client import models as sdk
from qdrant_client.http.exceptions import UnexpectedResponse as SDKError

from vector_core.storage import models
from vector_core.storage.qdrant import QdrantConnectionError, QdrantStorage
from vector_core.storage.rest import (
    AsyncQdrantClient,
    ResourceExhaustedResponse,
    ResponseHandlingException,
    UnexpectedResponse,
)


def requests(client, m):
    name = "items"
    condition = m.Filter(
        must=[
            m.FieldCondition(key="tag", match=m.MatchAny(any=["a", "b"])),
            m.FieldCondition(
                key="created", range=m.DatetimeRange(gte=datetime(2020, 1, 1, tzinfo=UTC))
            ),
        ]
    )
    vector = m.SparseVector(indices=[2], values=[1.25])
    vectors = {"dense": [1.0], "sparse": vector}
    point = m.PointStruct(id=1, vector=vectors, payload={"text": "café", "key": None})
    strong = m.WriteOrdering.STRONG
    yield client.get_collections()
    yield client.get_collection(name)
    yield client.create_collection(
        name,
        vectors_config={"dense": m.VectorParams(size=1, distance=m.Distance.COSINE)},
        sparse_vectors_config={"sparse": m.SparseVectorParams()},
    )
    yield client.delete_collection(name)
    yield client.get_aliases()
    yield client.update_collection_aliases(
        change_aliases_operations=[
            m.DeleteAliasOperation(delete_alias=m.DeleteAlias(alias_name="live")),
            m.CreateAliasOperation(
                create_alias=m.CreateAlias(collection_name=name, alias_name="live")
            ),
        ]
    )
    for schema in (
        m.PayloadSchemaType.KEYWORD,
        m.TextIndexParams(
            type=m.TextIndexType.TEXT,
            tokenizer=m.TokenizerType.WORD,
            lowercase=True,
            phrase_matching=True,
        ),
    ):
        yield client.create_payload_index(name, field_name="text", field_schema=schema, wait=True)
    yield client.upsert(name, [point])
    yield client.upsert(name, sdk.Batch(ids=[1], vectors=[[1.0]]), wait=False)
    yield client.query_points_groups(name, group_by="tag", query=sdk.NearestQuery(nearest=[1.0]))
    yield client.upsert(name, [point], wait=True, ordering=strong)
    yield client.update_vectors(name, points=[m.PointVectors(id=1, vector=vectors)], wait=True)
    yield client.delete(name, points_selector=condition)
    yield client.delete(
        name, points_selector=m.FilterSelector(filter=condition), wait=True, ordering=strong
    )
    yield client.delete(
        name, points_selector=m.PointIdsList(points=[1]), wait=True, ordering=strong
    )
    yield client.set_payload(name, payload={"tag": "a"}, points=condition)
    yield client.set_payload(name, {"nested": [float("nan"), float("inf"), "NaN"]}, points=[1])
    yield client.set_payload(name, {"tag": "a"}, points=[1], wait=True, ordering=strong)
    yield client.count(name, count_filter=condition, exact=True)
    yield client.facet(name, key="tag", facet_filter=condition, limit=5, exact=True)
    yield client.scroll(
        name,
        scroll_filter=condition,
        limit=3,
        offset=1,
        with_vectors=["sparse"],
        with_payload=False,
    )
    yield client.scroll(name, limit=5)
    yield client.retrieve(name, ids=[1], with_payload=["tag"])
    for using, query in vectors.items():
        yield client.query_points(name, query=query, using=using, query_filter=condition, limit=4)
        yield client.query_points_groups(
            name,
            query=query,
            using=using,
            group_by="tag",
            group_size=1,
            limit=4,
            query_filter=condition,
            with_payload=False,
        )
    for fusion in (m.RrfQuery(rrf=m.Rrf(k=2)), m.FusionQuery(fusion=m.Fusion.RRF)):
        yield client.query_points(
            name,
            query=fusion,
            prefetch=[
                m.Prefetch(query=v, using=k, limit=10, filter=condition) for k, v in vectors.items()
            ],
            limit=3,
        )


@pytest.mark.parametrize("url", ["https://example.invalid:7443/root", "https://example.invalid"])
async def test_request_parity(monkeypatch, url):
    captured = []

    async def send(self, request, **kwargs):
        captured.append(
            (
                request.method,
                request.url.scheme,
                request.url.host,
                request.url.port,
                request.url.raw_path,
                json.loads(request.content) if request.content else None,
                request.extensions["timeout"],
                request.headers["api-key"],
            )
        )
        return httpx.Response(404, json={"status": {"error": "missing"}}, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    options = {"url": url, "timeout": 0.2, "api_key": "private"}
    reference = SDK(**options, check_compatibility=False)
    client = AsyncQdrantClient(**options)
    try:
        for instance, module, error in [
            (reference, sdk, SDKError),
            (client, models, UnexpectedResponse),
            (client, sdk, UnexpectedResponse),
        ]:
            captured.clear()
            for call in requests(instance, module):
                with pytest.raises(error):
                    await call
            if instance is reference:
                expected = captured.copy()
            else:
                assert captured == expected
    finally:
        await client.close()
        await reference.close()


@pytest.mark.parametrize(
    ("call", "invalid"),
    [
        (
            lambda c: c.upsert("c", []),
            [
                None,
                {},
                {"status": "error"},
                {"status": "acknowledged"},
                {"status": "completed", "operation_id": False},
            ],
        ),
        (lambda c: c.update_collection_aliases([]), [None, False, "false", 1, {}]),
        (
            lambda c: c.retrieve("c", [1], with_vectors=True),
            [
                [{"id": 1, "vector": vector}]
                for vector in (
                    None,
                    [None],
                    {"dense": [float("inf")]},
                    {"sparse": {"indices": [2], "values": [None]}},
                    {"sparse": {"indices": [2], "values": []}},
                )
            ],
        ),
        (
            lambda c: c.query_points("c", [1.0]),
            [{"points": [{"id": 1, "score": s, "version": 0}]} for s in (None, float("nan"))],
        ),
        (lambda c: c.scroll("c"), [{"points": [], "next_page_offset": False}]),
        (lambda c: c.get_aliases(), [{"aliases": {}}]),
        (lambda c: c.count("c"), [{"count": "0"}]),
    ],
)
async def test_reject_malformed_results(monkeypatch, call, invalid):
    async def send(self, request, **kwargs):
        return response

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    client = AsyncQdrantClient("https://example.invalid")
    try:
        for result in invalid:
            response = httpx.Response(200, content=json.dumps({"status": "ok", "result": result}))
            with pytest.raises(ResponseHandlingException):
                await call(client)
    finally:
        await client.close()


async def test_require_confirmed_response(monkeypatch):
    async def send(self, request, **kwargs):
        return response

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    client = AsyncQdrantClient("https://example.invalid")
    try:
        for code, status in [(206, "ok"), (200, {"error": "failed"})]:
            response = httpx.Response(code, json={"status": status, "result": True})
            with pytest.raises(UnexpectedResponse if code == 206 else ResponseHandlingException):
                await client.update_collection_aliases([])
        response = httpx.Response(429, headers={"Retry-After": "9"})
        with pytest.raises(ResourceExhaustedResponse) as limited:
            await client.get_collections()
        assert limited.value.retry_after_s == 9
        response = httpx.Response(
            200, json={"status": "ok", "result": {"operation_id": 0, "status": "acknowledged"}}
        )
        result = await client.upsert("c", [], wait=False)
        assert result.status == sdk.UpdateStatus.ACKNOWLEDGED and result.operation_id == 0
    finally:
        await client.close()


async def test_request_failures_hide_credentials(monkeypatch):
    storage = QdrantStorage(url="https://user:password@example.invalid", api_key="private")

    async def send(self, request, **kwargs):
        if request.url.path.endswith("/missing"):
            return httpx.Response(404, content=b"private", request=request)
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with storage:
        client = await storage.get_client()
        with pytest.raises(UnexpectedResponse) as missing:
            await client.get_collection("missing")
        assert missing.value.status_code == 404 and missing.value.content == b"private"
        with pytest.raises(ResponseHandlingException) as failure:
            await client.get_collections()
        assert isinstance(failure.value.__cause__, httpx.ConnectError)
        with pytest.raises(QdrantConnectionError) as offline:
            await storage.collection_exists("missing")
        for caught in (missing, failure, offline):
            assert "private" not in str(caught.value) and "password" not in str(caught.value)


async def test_shard_keys_of_selectors_are_sent(monkeypatch):
    """The SDK drops them, and changes points in other shards too."""
    bodies = []

    async def send(self, request, **kwargs):
        bodies.append(json.loads(request.content))
        result = {"operation_id": 1, "status": "completed"}
        return httpx.Response(200, json={"status": "ok", "result": result}, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    client = AsyncQdrantClient(url="http://localhost")
    for selector in (
        sdk.PointIdsList(points=[1], shard_key="a"),
        sdk.FilterSelector(filter=sdk.Filter(must=[]), shard_key="a"),
    ):
        await client.delete("items", points_selector=selector)
        await client.set_payload("items", {"tag": "b"}, points=selector)
    assert [body["shard_key"] for body in bodies] == ["a"] * 4
