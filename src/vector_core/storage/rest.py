"""Async Qdrant REST operations used by the storage and search layers."""

from types import SimpleNamespace as Result
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from vector_core.storage.models import (
    GroupsResult,
    PointGroup,
    QueryResponse,
    Record,
    ScoredPoint,
    SparseVector,
    encode,
)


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


def _collection(name: str) -> str:
    return "collections/" + quote(name, safe="")


def _points(name: str) -> str:
    return _collection(name) + "/points"


def _selector(points: Any) -> dict[str, Any]:
    if isinstance(points, list):
        return {"points": points}
    if hasattr(points, "points"):
        return {"points": points.points}
    return {"filter": getattr(points, "filter", points)}


def _record(data: dict[str, Any]) -> dict[str, Any]:
    vector = data.get("vector")
    if isinstance(vector, dict):
        for key, value in vector.items():
            if isinstance(value, dict) and "indices" in value:
                vector[key] = SparseVector(**value)
    return data


class AsyncQdrantClient:
    def __init__(self, url: str, api_key: str | None = None, timeout: int = 5):
        # Keep Qdrant's default port and path prefix, never URL credentials or query strings.
        parts = urlsplit(url if "://" in url else f"//{url}")
        scheme = parts.scheme or ("https" if api_key else "http")
        base = httpx.URL(
            scheme=scheme, host=parts.hostname or "", port=parts.port or 6333, path=parts.path
        )
        self._client = httpx.AsyncClient(
            base_url=base, headers={"api-key": api_key} if api_key else {}, timeout=timeout
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        wait: bool | None = None,
        ordering: str | None = None,
    ) -> Any:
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
            if not response.is_success:
                raise UnexpectedResponse(
                    response.status_code, response.reason_phrase, response.content, response.headers
                )
            return response.json()["result"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            raise ResponseHandlingException(error) from error

    async def get_collections(self) -> Result:
        data = await self._request("GET", "collections")
        return Result(collections=[Result(**item) for item in data["collections"]])

    async def get_collection(self, collection_name: str) -> Result:
        data = await self._request("GET", _collection(collection_name))
        config = data["config"]
        params = config["params"]
        vectors = params.get("vectors")
        if isinstance(vectors, dict) and isinstance(vectors.get("size"), int):
            params["vectors"] = Result(**vectors)
        elif isinstance(vectors, dict):
            params["vectors"] = {name: Result(**spec) for name, spec in vectors.items()}
        config["params"] = Result(**params)
        data["config"] = Result(**config)
        for key, schema in data["payload_schema"].items():
            index = schema.get("params")
            schema["params"] = Result(**index) if index else None
            data["payload_schema"][key] = Result(**schema)
        return Result(**data)

    async def create_collection(
        self, collection_name: str, vectors_config: Any, sparse_vectors_config: Any = None
    ) -> bool:
        return bool(
            await self._request(
                "PUT",
                _collection(collection_name),
                {"vectors": vectors_config, "sparse_vectors": sparse_vectors_config},
            )
        )

    async def delete_collection(self, collection_name: str) -> bool:
        return bool(await self._request("DELETE", _collection(collection_name)))

    async def get_aliases(self) -> Result:
        data = await self._request("GET", "aliases")
        return Result(aliases=[Result(**item) for item in data["aliases"]])

    async def update_collection_aliases(self, change_aliases_operations: list[Any]) -> bool:
        return bool(
            await self._request(
                "POST", "collections/aliases", {"actions": change_aliases_operations}
            )
        )

    async def create_payload_index(
        self, collection_name: str, field_name: str, field_schema: Any, wait: bool = True
    ) -> Any:
        return await self._request(
            "PUT",
            _collection(collection_name) + "/index",
            {"field_name": field_name, "field_schema": field_schema},
            wait=wait,
        )

    async def upsert(
        self,
        collection_name: str,
        points: list[Any],
        wait: bool = True,
        ordering: str | None = None,
    ) -> Any:
        return await self._request(
            "PUT", _points(collection_name), {"points": points}, wait=wait, ordering=ordering
        )

    async def update_vectors(
        self, collection_name: str, points: list[Any], wait: bool = True
    ) -> Any:
        return await self._request(
            "PUT", _points(collection_name) + "/vectors", {"points": points}, wait=wait
        )

    async def delete(
        self,
        collection_name: str,
        points_selector: Any,
        wait: bool = True,
        ordering: str | None = None,
    ) -> Any:
        return await self._request(
            "POST",
            _points(collection_name) + "/delete",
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
    ) -> Any:
        return await self._request(
            "POST",
            _points(collection_name) + "/payload",
            {"payload": payload, **_selector(points)},
            wait=wait,
            ordering=ordering,
        )

    async def count(
        self, collection_name: str, count_filter: Any = None, exact: bool = True
    ) -> Result:
        return Result(
            **await self._request(
                "POST",
                _points(collection_name) + "/count",
                {"filter": count_filter, "exact": exact},
            )
        )

    async def facet(
        self,
        collection_name: str,
        key: str,
        facet_filter: Any = None,
        limit: int = 10,
        exact: bool = False,
    ) -> Result:
        data = await self._request(
            "POST",
            _collection(collection_name) + "/facet",
            {"key": key, "filter": facet_filter, "limit": limit, "exact": exact},
        )
        return Result(hits=[Result(**item) for item in data["hits"]])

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
        data = await self._request(
            "POST",
            _points(collection_name) + "/scroll",
            {
                "offset": offset,
                "limit": limit,
                "filter": scroll_filter,
                "with_payload": with_payload,
                "with_vector": with_vectors,
            },
        )
        return [Record(**_record(item)) for item in data["points"]], data.get("next_page_offset")

    async def retrieve(
        self, collection_name: str, ids: Any, with_payload: Any = True, with_vectors: Any = False
    ) -> list[Record]:
        data = await self._request(
            "POST",
            _points(collection_name),
            {"ids": ids, "with_payload": with_payload, "with_vector": with_vectors},
        )
        return [Record(**_record(item)) for item in data]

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
        if isinstance(query, list) or hasattr(query, "indices"):
            query = {"nearest": query}
        data = await self._request(
            "POST",
            _points(collection_name) + "/query",
            {
                "query": query,
                "using": using,
                "prefetch": prefetch,
                "filter": query_filter,
                "limit": limit,
                "with_payload": with_payload,
                "with_vector": with_vectors,
            },
        )
        return QueryResponse(points=[ScoredPoint(**_record(item)) for item in data["points"]])

    async def query_points_groups(
        self,
        collection_name: str,
        query: Any,
        *,
        using: str,
        group_by: str,
        group_size: int,
        limit: int,
        query_filter: Any = None,
        with_payload: Any = True,
        with_vectors: Any = False,
    ) -> GroupsResult:
        data = await self._request(
            "POST",
            _points(collection_name) + "/query/groups",
            {
                "query": {"nearest": query},
                "using": using,
                "filter": query_filter,
                "group_by": group_by,
                "group_size": group_size,
                "limit": limit,
                "with_payload": with_payload,
                "with_vector": with_vectors,
            },
        )
        return GroupsResult(
            [
                PointGroup(group["id"], [ScoredPoint(**_record(item)) for item in group["hits"]])
                for group in data["groups"]
            ]
        )
