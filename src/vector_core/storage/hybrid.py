"""Hybrid search with RRF (Reciprocal Rank Fusion)."""

import asyncio
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import groupby
from typing import Any, TypeVar, cast

from vector_core.embeddings.sparse import SparseVector
from vector_core.search.rank_fusion import _fuse_ranked_lists
from vector_core.settings import settings
from vector_core.storage.models import (
    FieldCondition,
    Filter,
    HasIdCondition,
    PointGroup,
    Prefetch,
    Rrf,
    RrfQuery,
    ScoredPoint,
)
from vector_core.storage.models import (
    SparseVector as QdrantSparseVector,
)
from vector_core.storage.qdrant import QdrantStorage
from vector_core.storage.rest import AsyncQdrantClient
from vector_core.utils.async_helpers import _gather_requests

T = TypeVar("T", ScoredPoint, PointGroup)


def _stable_ties(ranked: Sequence[T], score: Callable[[T], float]) -> list[T]:
    """Order equally scored neighbors by ID, as Qdrant returns them in arbitrary order."""
    return [
        item
        for _, tied in groupby(ranked, key=score)
        for item in sorted(tied, key=lambda item: (str(item.id), type(item.id).__name__))
    ]


def _group_values(payload: dict[str, Any], path: str) -> list[Any]:
    """Resolve nested group keys, including array wildcards and numeric indices."""
    values: list[Any] = [payload]
    for field, index in re.findall(r'("[^"]*"|[\w-]+)|\[(\d*)\]', path):
        if field:
            key = field.strip('"')
            values = [v[key] for v in values if isinstance(v, dict) and key in v]
        elif index:
            values = [v[int(index)] for v in values if isinstance(v, list) and len(v) > int(index)]
        else:
            values = [item for v in values if isinstance(v, list) for item in v]
    return [item for v in values for item in (v if isinstance(v, list) else [v])]


def _score(point: ScoredPoint) -> float:
    return point.score or 0.0


@dataclass
class SearchResult:
    """Generic search result with score and payload."""

    id: int | str
    score: float
    payload: dict[str, Any]


R = TypeVar("R", ScoredPoint, SearchResult)


class HybridSearcher:
    """
    Combines dense and sparse search results using RRF.

    Reciprocal Rank Fusion formula, with ranks counted from 1:
    score = dense_weight/(k + dense_rank) + sparse_weight/(k + sparse_rank)

    Features:
    - Configurable weights for dense vs sparse
    - Fast path using Qdrant's built-in RRF when weights are equal
    - Slow path with custom weighted RRF for unequal weights
    """

    def __init__(
        self,
        storage: QdrantStorage,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
        rrf_k: int | None = None,
    ):
        """
        Initialize hybrid searcher.

        Args:
            storage: QdrantStorage instance
            dense_weight: Weight for dense (semantic) vectors. Default from settings.
            sparse_weight: Weight for sparse (keyword) vectors. Default from settings.
            rrf_k: RRF constant (higher = smoother ranking). Default from settings.
        """
        self.storage = storage
        self.dense_weight = dense_weight if dense_weight is not None else settings.dense_weight
        self.sparse_weight = sparse_weight if sparse_weight is not None else settings.sparse_weight
        self.rrf_k = rrf_k if rrf_k is not None else settings.rrf_k

    def _weighted_rrf(
        self,
        dense_results: list[R],
        sparse_results: list[R],
        dense_weight: float,
        sparse_weight: float,
        k: int,
        *,
        limit: int | None = None,
    ) -> list[tuple[R, float]]:
        """
        Compute weighted Reciprocal Rank Fusion.

        Args:
            dense_results: Results from dense vector search
            sparse_results: Results from sparse vector search
            dense_weight: Weight for dense results
            sparse_weight: Weight for sparse results
            k: RRF constant
            limit: Maximum number of winners to materialize

        Returns:
            List of (point, rrf_score) tuples sorted by score descending
        """
        fused = _fuse_ranked_lists(
            [dense_results, sparse_results],
            key=lambda point: cast(int | str, point.id),
            weights=[max(0, dense_weight), max(0, sparse_weight)],
            k=k,
            limit=limit,
            prefer_best_rank=False,
        )
        return [(result.item, result.score) for result in fused]

    async def search(  # noqa: PLR0917
        self,
        collection: str,
        dense_query: list[float],
        sparse_query: SparseVector,
        limit: int = 10,
        prefetch_limit: int | None = None,
        filter_conditions: Sequence[FieldCondition] | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
        group_by: str | None = None,
    ) -> list[SearchResult]:
        """
        Perform hybrid search with RRF fusion.

        Args:
            collection: Collection name
            dense_query: Dense query vector
            sparse_query: Sparse query vector
            limit: Max results to return
            prefetch_limit: How many candidates to fetch from each search type.
                           Higher = better quality but slower. Default from settings.
            filter_conditions: Optional filter conditions
            dense_weight: Override default dense weight
            sparse_weight: Override default sparse weight
            group_by: Optional payload field for distinct-group retrieval. Groups are
                      fused by group ID; result IDs remain representative point IDs.

        Returns:
            List of SearchResult ordered by relevance
        """
        dense_weight = dense_weight if dense_weight is not None else self.dense_weight
        sparse_weight = sparse_weight if sparse_weight is not None else self.sparse_weight
        if limit <= 0 or (dense_weight <= 0 and sparse_weight <= 0):
            return []

        client = await self.storage._get_client()
        prefetch_limit = max(prefetch_limit or settings.rrf_prefetch_limit, limit)
        query_filter = Filter(must=list(filter_conditions)) if filter_conditions else None

        if group_by is not None:
            return await self._search_grouped(
                client,
                collection=collection,
                dense_query=dense_query,
                sparse_query=sparse_query,
                group_by=group_by,
                limit=limit,
                prefetch_limit=prefetch_limit,
                query_filter=query_filter,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
            )

        qdrant_sparse = QdrantSparseVector(indices=sparse_query.indices, values=sparse_query.values)

        # Fast path: If one weight is 0, skip that search entirely
        if dense_weight <= 0 < sparse_weight or sparse_weight <= 0 < dense_weight:
            using = "sparse" if sparse_weight > 0 else "dense"
            try:
                async with asyncio.timeout(settings.search_timeout):
                    return await self._server_ranked(
                        client,
                        collection,
                        query=qdrant_sparse if using == "sparse" else dense_query,
                        using=using,
                        limit=limit,
                        prefetch_limit=prefetch_limit,
                        query_filter=query_filter,
                    )
            except TimeoutError as e:
                raise TimeoutError(
                    f"{using.capitalize()}-only search timed out after "
                    f"{settings.search_timeout}s (collection={collection!r}, limit={limit})"
                ) from e

        # If equal weights, use fast Qdrant built-in RRF fusion
        if dense_weight == sparse_weight:
            try:
                async with asyncio.timeout(settings.search_timeout):
                    return await self._server_ranked(
                        client,
                        collection,
                        prefetch=[
                            Prefetch(
                                query=qdrant_sparse,
                                using="sparse",
                                limit=prefetch_limit,
                                filter=query_filter,
                            ),
                            Prefetch(
                                query=dense_query,
                                using="dense",
                                limit=prefetch_limit,
                                filter=query_filter,
                            ),
                        ],
                        # Qdrant counts ranks from 0, so k + 1 gives the formula above.
                        query=RrfQuery(rrf=Rrf(k=self.rrf_k + 1)),
                        limit=limit,
                        prefetch_limit=prefetch_limit,
                        query_filter=query_filter,
                        weight=dense_weight,
                    )
            except TimeoutError as e:
                raise TimeoutError(
                    f"Hybrid RRF search timed out after {settings.search_timeout}s "
                    f"(collection={collection!r}, limit={limit}, "
                    f"prefetch_limit={prefetch_limit})"
                ) from e
        else:
            # Run separate searches for weighted fusion
            try:
                async with asyncio.timeout(settings.search_timeout):
                    dense_response, sparse_response = await _gather_requests(
                        client.query_points(
                            collection,
                            query=dense_query,
                            using="dense",
                            limit=prefetch_limit,
                            query_filter=query_filter,
                            with_payload=False,
                        ),
                        client.query_points(
                            collection,
                            query=qdrant_sparse,
                            using="sparse",
                            limit=prefetch_limit,
                            query_filter=query_filter,
                            with_payload=False,
                        ),
                    )
                    scored_points = self._weighted_rrf(
                        _stable_ties(dense_response.points, _score),
                        _stable_ties(sparse_response.points, _score),
                        dense_weight,
                        sparse_weight,
                        k=self.rrf_k,
                        limit=limit,
                    )
                    payloads = await self._payloads(
                        client, collection, [point.id for point, _ in scored_points], query_filter
                    )
                    return [
                        SearchResult(cast(int | str, point.id), score, payloads[point.id])
                        for point, score in scored_points
                        if point.id in payloads
                    ]
            except TimeoutError as e:
                raise TimeoutError(
                    f"Weighted hybrid search timed out after {settings.search_timeout}s "
                    f"(collection={collection!r}, limit={limit}, "
                    f"dense_weight={dense_weight}, sparse_weight={sparse_weight})"
                ) from e

    async def _server_ranked(
        self,
        client: AsyncQdrantClient,
        collection: str,
        *,
        query: list[float] | QdrantSparseVector | RrfQuery,
        limit: int,
        prefetch_limit: int,
        query_filter: Filter | None,
        using: str | None = None,
        prefetch: list[Prefetch] | None = None,
        weight: float = 1.0,
    ) -> list[SearchResult]:
        """Look one result past the cutoff so untied searches still take one request."""

        async def fetch(size: int, *, with_payload: bool) -> list[ScoredPoint]:
            response = await client.query_points(
                collection,
                query=query,
                using=using,
                prefetch=prefetch,
                query_filter=None if prefetch else query_filter,
                limit=size,
                with_payload=with_payload,
            )
            return response.points

        # RRF can return the union of both prefetches, even when they are disjoint.
        bound = prefetch_limit * (len(prefetch) if prefetch else 1)
        points = await fetch(min(limit + 1, bound), with_payload=True)
        probe = {point.id: point for point in points}
        if limit < len(points) < bound and _score(points[limit - 1]) == _score(points[limit]):
            # Re-rank the whole window: arbitrary tie order makes paging by offset unsafe.
            points = await fetch(bound, with_payload=False)
        winners = _stable_ties(points, _score)[:limit]
        payloads = {}
        missing = []
        for point in winners:
            prior = probe.get(point.id)
            if prior is None or (prior is not point and prior.version != point.version):
                missing.append(point.id)
            else:
                payloads[point.id] = prior.payload
        if missing:
            payloads.update(await self._payloads(client, collection, missing, query_filter))
        return [
            SearchResult(cast(int | str, p.id), _score(p) * weight, dict(payloads[p.id] or {}))
            for p in winners
            if p.id in payloads
        ]

    @staticmethod
    async def _payloads(
        client: Any, collection: str, ids: list[Any], query_filter: Filter | None
    ) -> dict[Any, dict[str, Any]]:
        """Fetch the payloads of the final results only, as candidates' payloads can be large.

        A point deleted since it was ranked is missing, and so is one changed so
        that the filter of the search no longer admits it.
        """
        if not ids:
            return {}
        if query_filter is None:
            records = await client.retrieve(collection, ids=ids, with_payload=True)
        else:
            records, _ = await client.scroll(
                collection,
                scroll_filter=Filter(must=[HasIdCondition(has_id=ids), query_filter]),
                limit=len(ids),
                with_payload=True,
            )
        return {record.id: dict(record.payload or {}) for record in records}

    async def _search_grouped(
        self,
        client: Any,
        *,
        collection: str,
        dense_query: list[float],
        sparse_query: SparseVector,
        group_by: str,
        limit: int,
        prefetch_limit: int,
        query_filter: Filter | None,
        dense_weight: float,
        sparse_weight: float,
    ) -> list[SearchResult]:
        """Fuse distinct groups, retaining the strongest RRF-contributing hit.

        Dense and sparse raw scores have different scales. Representative selection
        therefore uses weighted rank contribution, with dense-first ties.
        """
        queries = []
        weights = []
        for query, using, weight in (
            (dense_query, "dense", dense_weight),
            (
                QdrantSparseVector(indices=sparse_query.indices, values=sparse_query.values),
                "sparse",
                sparse_weight,
            ),
        ):
            if weight <= 0:
                continue
            queries.append(
                client.query_points_groups(
                    collection,
                    query=query,
                    using=using,
                    group_by=group_by,
                    group_size=1,
                    limit=prefetch_limit,
                    query_filter=query_filter,
                    with_payload=False,
                )
            )
            weights.append(weight)

        try:
            async with asyncio.timeout(settings.search_timeout):
                responses = await _gather_requests(*queries)
                ranked_groups = [
                    _stable_ties(response.groups, lambda group: _score(group.hits[0]))
                    for response in responses
                ]
                fused = _fuse_ranked_lists(
                    ranked_groups,
                    key=lambda group: cast(int | str, group.id),
                    weights=weights,
                    k=self.rrf_k,
                    limit=limit,
                    prefer_best_rank=False,
                )
                winners = []
                for result in fused:
                    branch = max(
                        result.ranks,
                        key=lambda index: (
                            weights[index] / (max(0, self.rrf_k) + result.ranks[index])
                        ),
                    )
                    group = ranked_groups[branch][result.ranks[branch] - 1]
                    winners.append((group.hits[0].id, result.score, group.id))
                # One point can represent several groups on an array-valued field.
                ids = list(dict.fromkeys(point_id for point_id, _, _ in winners))
                payloads = await self._payloads(client, collection, ids, query_filter)
                return [
                    SearchResult(cast(int | str, point_id), score, payloads[point_id])
                    for point_id, score, group_id in winners
                    # A point may have moved to another group since it was ranked.
                    if any(
                        value == group_id and type(value) is type(group_id)
                        for value in _group_values(payloads.get(point_id, {}), group_by)
                    )
                ]
        except TimeoutError as e:
            raise TimeoutError(
                f"Grouped hybrid search timed out after {settings.search_timeout}s "
                f"(collection={collection!r}, group_by={group_by!r}, limit={limit}, "
                f"prefetch_limit={prefetch_limit})"
            ) from e

    def fuse_results(
        self,
        dense_results: list[SearchResult],
        sparse_results: list[SearchResult],
        limit: int = 10,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
    ) -> list[SearchResult]:
        """
        Fuse pre-computed search results using weighted RRF.

        This is useful when you've already retrieved results separately.

        Args:
            dense_results: Results from dense search
            sparse_results: Results from sparse search
            limit: Max results to return
            dense_weight: Override default dense weight
            sparse_weight: Override default sparse weight

        Returns:
            Fused results ordered by RRF score
        """
        dense_weight = dense_weight if dense_weight is not None else self.dense_weight
        sparse_weight = sparse_weight if sparse_weight is not None else self.sparse_weight

        fused = self._weighted_rrf(
            dense_results, sparse_results, dense_weight, sparse_weight, self.rrf_k, limit=limit
        )
        return [SearchResult(point.id, score, point.payload) for point, score in fused]
