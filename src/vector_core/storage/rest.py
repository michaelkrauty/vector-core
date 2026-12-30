"""Async Qdrant REST operations used by the storage and search layers."""

import math
from collections.abc import Callable
from types import SimpleNamespace as Result
from typing import Any, TypeVar
from urllib.parse import quote, urlsplit
from uuid import UUID

import httpx

from vector_core.storage.models import (
    GroupsResult,
    PointGroup,
    QueryResponse,
    Record,
    ScoredPoint,
    SparseVector,
    UpdateStatus,
    encode,
)

T = TypeVar("T")


class UnexpectedResponse(Exception):
    def __init__(
        self, status_code: int, reason_phrase: str, content: bytes, headers: httpx.Headers
    ):
        self.status_code = status_code
        self.reason_phrase = reason_phrase
        self.content = content
        self.headers = headers
        super().__init__(f"Qdrant rejected request: HTTP {status_code}")


class ResponseHandlingException(Exception):
    def __init__(self, source: Exception):
        self.source = source
        super().__init__(f"Qdrant request failed: {type(source).__name__}" if str(source) else "")


class ResourceExhaustedResponse(UnexpectedResponse):
    def __init__(self, response: httpx.Response, retry_after_s: int):
        super().__init__(429, response.reason_phrase, response.content, response.headers)
        self.retry_after_s = retry_after_s


def _collection(name: str) -> str:
    return "collections/" + quote(name, safe="")


def _points(name: str) -> str:
    return _collection(name) + "/points"


def _selector(points: Any) -> dict[str, Any]:
    if isinstance(points, list):
        return {"points": points}
    shard_key = getattr(points, "shard_key", None)
    if hasattr(points, "points"):
        return {"points": points.points, "shard_key": shard_key}
    return {"filter": getattr(points, "filter", points), "shard_key": shard_key}


def _query(query: Any) -> Any:
    if isinstance(query, (list, int, str, UUID)) or hasattr(query, "indices"):
        return {"nearest": query}
    return query


def _array(value: Any) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError("Expected a Qdrant array")
    return value


def _uint(value: Any) -> int:
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError("Expected an unsigned Qdrant integer")
    return value


def _point_id(value: Any) -> None:
    if isinstance(value, str):
        UUID(value)
    else:
        _uint(value)


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value: Any) -> Any:
    if isinstance(value, dict):
        indices, values = _array(value["indices"]), _array(value["values"])
        if len(indices) != len(values) or not all(_uint(i) < 2**32 for i in indices):
            raise ValueError("Invalid sparse indices")
        if not all(map(_finite, values)):
            raise ValueError("Invalid sparse values")
        return SparseVector(indices, values)
    rows = _array(value)
    if not rows or not isinstance(rows[0], list):
        rows = [rows]
    if not all(all(map(_finite, _array(row))) for row in rows):
        raise ValueError("Invalid dense vector")
    return value


def _records(points: Any, model: type[T], vectors: Any) -> list[T]:
    records = []
    for item in _array(points):
        _point_id(item["id"])
        if item.get("payload") is not None and not isinstance(item["payload"], dict):
            raise ValueError("Invalid point payload")
        if model is ScoredPoint:
            _uint(item["version"])
            if not _finite(item["score"]):
                raise ValueError("Invalid point score")
        vector = item.get("vector")
        if isinstance(vector, dict):
            item["vector"] = {key: _vector(value) for key, value in vector.items()}
        elif vector is not None or vectors:
            _vector(vector)
        records.append(model(**item))
    return records


def _page(data: Any, vectors: Any) -> tuple[list[Record], Any]:
    offset = data.get("next_page_offset")
    if offset is not None:
        _point_id(offset)
    return _records(data["points"], Record, vectors), offset


def _groups(data: Any, vectors: Any) -> GroupsResult:
    groups = []
    for group in _array(data["groups"]):
        hits = _records(group["hits"], ScoredPoint, vectors)
        if not hits or type(group["id"]) not in (str, int):
            raise ValueError("Invalid point group")
        groups.append(PointGroup(group["id"], hits))
    return GroupsResult(groups)


def _collection_info(data: Any) -> Result:
    config = data["config"]
    params = config["params"]
    vectors = params.get("vectors")
    if isinstance(vectors, dict) and type(vectors.get("size")) is int:
        _uint(vectors["size"])
        params["vectors"] = Result(**vectors)
    elif vectors is not None:
        for spec in vectors.values():
            _uint(spec["size"])
        params["vectors"] = {name: Result(**spec) for name, spec in vectors.items()}
    else:
        params["vectors"] = None
    config["params"] = Result(**params)
    data["config"] = Result(**config)
    for key, schema in data["payload_schema"].items():
        if not isinstance(schema["data_type"], str):
            raise ValueError("Invalid payload schema")
        index = schema.get("params")
        schema["params"] = Result(**index) if index is not None else None
        data["payload_schema"][key] = Result(**schema)
    return Result(**data)


def _named(data: Any, key: str, *fields: str) -> Result:
    items = _array(data[key])
    if not all(isinstance(item[field], str) and item[field] for item in items for field in fields):
        raise ValueError("Invalid collection name or alias")
    return Result(**{key: [Result(**item) for item in items]})


def _boolean(value: Any) -> bool:
    if type(value) is not bool:
        raise ValueError("Expected a boolean result")
    return value


def _confirmed(value: Any) -> bool:
    if value is not True:
        raise ValueError("Unconfirmed alias change")
    return True


def _update(data: Any, wait: bool) -> Result:
    status = UpdateStatus(data["status"])
    if wait and status != UpdateStatus.COMPLETED:
        raise ValueError("Unconfirmed Qdrant update")
    operation_id = data.get("operation_id")
    if operation_id is not None:
        _uint(operation_id)
    return Result(status=status, operation_id=operation_id)


class AsyncQdrantClient:
    def __init__(self, url: str, api_key: str | None = None, timeout: float = 5):
        # Keep Qdrant's default port and path prefix, never URL credentials or query strings.
        parts = urlsplit(url if "://" in url else f"//{url}")
        scheme = parts.scheme or ("https" if api_key else "http")
        base = httpx.URL(
            scheme=scheme, host=parts.hostname or "", port=parts.port or 6333, path=parts.path
        )
        # Idle sockets belong to the loop which opened them. The next request
        # or close may run after that loop has gone away.
        self._client = httpx.AsyncClient(
            base_url=base,
            headers={"api-key": api_key} if api_key else {},
            timeout=math.ceil(timeout),
            limits=httpx.Limits(
                max_connections=None if base.host in ("localhost", "127.0.0.1") else 100,
                max_keepalive_connections=0,
            ),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        parse: Callable[[Any], T],
        body: dict[str, Any] | None = None,
        *,
        wait: bool | None = None,
        ordering: str | None = None,
    ) -> T:
        params = {k: v for k, v in {"wait": wait, "ordering": ordering}.items() if v is not None}
        content = (
            encode({k: v for k, v in body.items() if v is not None}) if body is not None else None
        )
        try:
            response = await self._client.request(
                method,
                path,
                params=params,
                content=content,
                headers={"Content-Type": "application/json"} if body is not None else {},
            )
            if response.status_code != 200:
                retry = response.headers.get("Retry-After", "")
                if response.status_code == 429 and retry.isdecimal():
                    raise ResourceExhaustedResponse(response, int(retry))
                raise UnexpectedResponse(
                    response.status_code, response.reason_phrase, response.content, response.headers
                )
            data = response.json()
            if data["status"] != "ok":
                raise ValueError("Unsuccessful Qdrant response")
            return parse(data["result"])
        except (
            httpx.HTTPError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            OverflowError,
        ) as error:
            raise ResponseHandlingException(error) from error

    async def get_collections(self) -> Result:
        return await self._request("GET", "collections", lambda d: _named(d, "collections", "name"))

    async def get_collection(self, collection_name: str) -> Result:
        return await self._request("GET", _collection(collection_name), _collection_info)

    async def create_collection(
        self, collection_name: str, vectors_config: Any, sparse_vectors_config: Any = None
    ) -> bool:
        return await self._request(
            "PUT",
            _collection(collection_name),
            _boolean,
            {"vectors": vectors_config, "sparse_vectors": sparse_vectors_config},
        )

    async def delete_collection(self, collection_name: str) -> bool:
        return await self._request("DELETE", _collection(collection_name), _boolean)

    async def get_aliases(self) -> Result:
        return await self._request(
            "GET", "aliases", lambda d: _named(d, "aliases", "alias_name", "collection_name")
        )

    async def update_collection_aliases(self, change_aliases_operations: list[Any]) -> bool:
        return await self._request(
            "POST", "collections/aliases", _confirmed, {"actions": change_aliases_operations}
        )

    async def create_payload_index(
        self, collection_name: str, field_name: str, field_schema: Any, wait: bool = True
    ) -> Result:
        return await self._request(
            "PUT",
            _collection(collection_name) + "/index",
            lambda d: _update(d, wait),
            {"field_name": field_name, "field_schema": field_schema},
            wait=wait,
        )

    async def upsert(
        self,
        collection_name: str,
        points: Any,
        wait: bool = True,
        ordering: str | None = None,
    ) -> Result:
        key = "batch" if hasattr(points, "ids") and hasattr(points, "vectors") else "points"
        return await self._request(
            "PUT",
            _points(collection_name),
            lambda d: _update(d, wait),
            {key: points},
            wait=wait,
            ordering=ordering,
        )

    async def update_vectors(
        self,
        collection_name: str,
        points: list[Any],
        wait: bool = True,
        ordering: str | None = None,
    ) -> Result:
        return await self._request(
            "PUT",
            _points(collection_name) + "/vectors",
            lambda d: _update(d, wait),
            {"points": points},
            wait=wait,
            ordering=ordering,
        )

    async def delete(
        self,
        collection_name: str,
        points_selector: Any,
        wait: bool = True,
        ordering: str | None = None,
    ) -> Result:
        return await self._request(
            "POST",
            _points(collection_name) + "/delete",
            lambda d: _update(d, wait),
            _selector(points_selector),
            wait=wait,
            ordering=ordering,
        )

    async def set_payload(
        self,
        collection_name: str,
        payload: dict[str, Any],
        points: Any,
        wait: bool = True,
        ordering: str | None = None,
    ) -> Result:
        return await self._request(
            "POST",
            _points(collection_name) + "/payload",
            lambda d: _update(d, wait),
            {"payload": payload, **_selector(points)},
            wait=wait,
            ordering=ordering,
        )

    async def count(
        self, collection_name: str, count_filter: Any = None, exact: bool = True
    ) -> Result:
        return await self._request(
            "POST",
            _points(collection_name) + "/count",
            lambda d: Result(count=_uint(d["count"])),
            {"filter": count_filter, "exact": exact},
        )

    async def facet(
        self,
        collection_name: str,
        key: str,
        facet_filter: Any = None,
        limit: int = 10,
        exact: bool = False,
    ) -> Result:
        return await self._request(
            "POST",
            _collection(collection_name) + "/facet",
            lambda d: Result(
                hits=[Result(value=i["value"], count=_uint(i["count"])) for i in _array(d["hits"])]
            ),
            {"key": key, "filter": facet_filter, "limit": limit, "exact": exact},
        )

    async def scroll(
        self,
        collection_name: str,
        *,
        scroll_filter: Any = None,
        limit: int = 10,
        offset: Any = None,
        with_payload: Any = True,
        with_vectors: Any = False,
    ) -> tuple[list[Record], Any]:
        return await self._request(
            "POST",
            _points(collection_name) + "/scroll",
            lambda d: _page(d, with_vectors),
            {
                "offset": offset,
                "limit": limit,
                "filter": scroll_filter,
                "with_payload": with_payload,
                "with_vector": with_vectors,
            },
        )

    async def retrieve(
        self, collection_name: str, ids: Any, with_payload: Any = True, with_vectors: Any = False
    ) -> list[Record]:
        return await self._request(
            "POST",
            _points(collection_name),
            lambda d: _records(d, Record, with_vectors),
            {"ids": ids, "with_payload": with_payload, "with_vector": with_vectors},
        )

    async def query_points(
        self,
        collection_name: str,
        query: Any,
        *,
        using: str | None = None,
        prefetch: Any = None,
        query_filter: Any = None,
        limit: int = 10,
        with_payload: Any = True,
        with_vectors: Any = False,
    ) -> QueryResponse:
        return await self._request(
            "POST",
            _points(collection_name) + "/query",
            lambda d: QueryResponse(points=_records(d["points"], ScoredPoint, with_vectors)),
            {
                "query": _query(query),
                "using": using,
                "prefetch": prefetch,
                "filter": query_filter,
                "limit": limit,
                "with_payload": with_payload,
                "with_vector": with_vectors,
            },
        )

    async def query_points_groups(
        self,
        collection_name: str,
        group_by: str,
        query: Any = None,
        *,
        using: str | None = None,
        group_size: int = 3,
        limit: int = 10,
        query_filter: Any = None,
        with_payload: Any = True,
        with_vectors: Any = False,
    ) -> GroupsResult:
        return await self._request(
            "POST",
            _points(collection_name) + "/query/groups",
            lambda d: _groups(d, with_vectors),
            {
                "query": _query(query),
                "using": using,
                "filter": query_filter,
                "group_by": group_by,
                "group_size": group_size,
                "limit": limit,
                "with_payload": with_payload,
                "with_vector": with_vectors,
            },
        )
