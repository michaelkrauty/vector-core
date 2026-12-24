"""Hybrid ranking and payload retrieval tests."""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    Rrf,
    RrfQuery,
    SparseVectorParams,
    VectorParams,
)
from qdrant_client.models import SparseVector as QdrantSparseVector

from vector_core.embeddings.sparse import SparseVector
from vector_core.storage.hybrid import HybridSearcher


def point(point_id: int, score: float) -> SimpleNamespace:
    return SimpleNamespace(id=point_id, score=score, payload=None)


def searcher(client: AsyncMock, dense: float = 0.7, sparse: float = 0.3) -> HybridSearcher:
    storage = MagicMock()
    storage._get_client = AsyncMock(return_value=client)
    return HybridSearcher(storage, dense_weight=dense, sparse_weight=sparse, rrf_k=10)


async def run_search(search: HybridSearcher, **kwargs: object):
    return await search.search("items", [1.0], SparseVector(indices=[0], values=[1.0]), **kwargs)


async def test_weighted_search_retrieves_only_winners_in_one_batch():
    client = AsyncMock()
    client.query_points.side_effect = [
        SimpleNamespace(points=[point(2, 0.9), point(1, 0.8)]),
        SimpleNamespace(points=[point(1, 0.9), point(2, 0.8)]),
    ]
    client.retrieve.return_value = [
        SimpleNamespace(id=1, payload={"value": "one"}),
        SimpleNamespace(id=2, payload={"value": "two"}),
    ]
    results = await run_search(searcher(client), limit=2)
    assert [(r.id, r.score, r.payload) for r in results] == [
        (2, pytest.approx(0.7 / 11 + 0.3 / 12), {"value": "two"}),
        (1, pytest.approx(0.7 / 12 + 0.3 / 11), {"value": "one"}),
    ]
    assert all(call.kwargs["with_payload"] is False for call in client.query_points.await_args_list)
    client.retrieve.assert_awaited_once_with("items", ids=[2, 1], with_payload=True)


async def test_empty_weighted_results_do_not_retrieve():
    client = AsyncMock()
    client.query_points.return_value = SimpleNamespace(points=[])
    assert await run_search(searcher(client)) == []
    client.retrieve.assert_not_awaited()


@pytest.mark.parametrize("requested,limit,expected", [(3, 5, 5), (12, 5, 12)])
async def test_prefetch_limit_covers_requested_result_limit(
    requested: int, limit: int, expected: int
):
    client = AsyncMock()
    client.query_points.return_value = SimpleNamespace(points=[])
    await run_search(searcher(client, 0.5, 0.5), limit=limit, prefetch_limit=requested)
    prefetch = client.query_points.await_args.kwargs["prefetch"]
    assert [p.limit for p in prefetch] == [expected, expected]


async def test_equal_weight_query_uses_one_based_rrf_constant():
    client = AsyncMock()
    client.query_points.return_value = SimpleNamespace(
        points=[SimpleNamespace(id=1, score=2 / 11, payload={"name": "one"})]
    )
    results = await run_search(searcher(client, 0.5, 0.5))
    assert client.query_points.await_args.kwargs["query"] == RrfQuery(rrf=Rrf(k=11))
    assert results[0].score == pytest.approx(0.5 / 11 + 0.5 / 11)
    assert results[0].payload == {"name": "one"}
    client.retrieve.assert_not_awaited()


@pytest.mark.parametrize("scores", [[0.9, 0.8, 0.8], [0.1, 0.2, 0.2]])
async def test_single_branch_preserves_score_order_and_sorts_ties(scores: list[float]):
    client = AsyncMock()
    client.query_points.return_value = SimpleNamespace(
        points=[point(3, scores[0]), point(2, scores[1]), point(1, scores[2])]
    )
    results = await run_search(searcher(client, 1, 0))
    assert [(r.id, r.score) for r in results] == [(3, scores[0]), (1, scores[1]), (2, scores[2])]


async def test_grouped_search_fetches_winners_and_sorts_tied_groups():
    client = AsyncMock()
    group = lambda group_id, hit: SimpleNamespace(id=group_id, hits=[point(hit, 0.5)])  # noqa: E731
    client.query_points_groups.side_effect = [
        SimpleNamespace(groups=[group(2, 20), group(1, 10)]),
        SimpleNamespace(groups=[group(2, 20), group(1, 10)]),
    ]
    client.retrieve.return_value = [
        SimpleNamespace(id=20, payload={"group": 2}),
        SimpleNamespace(id=10, payload={"group": 1}),
    ]
    results = await run_search(searcher(client), group_by="group", prefetch_limit=4, limit=2)
    assert [(r.id, r.score, r.payload) for r in results] == [
        (10, pytest.approx(1 / 11), {"group": 1}),
        (20, pytest.approx(1 / 12), {"group": 2}),
    ]
    assert all(
        c.kwargs["with_payload"] is False and c.kwargs["limit"] == 4
        for c in client.query_points_groups.await_args_list
    )
    client.retrieve.assert_awaited_once_with("items", ids=[10, 20], with_payload=True)


@pytest.fixture
async def corpus() -> AsyncIterator[AsyncQdrantClient]:
    """Points 1 to 4, which every search ranks in this order; 1 and 2 are in file a, others in b."""
    client = AsyncQdrantClient(location=":memory:")
    await client.create_collection(
        "items",
        vectors_config={"dense": VectorParams(size=1, distance=Distance.DOT)},
        sparse_vectors_config={"sparse": SparseVectorParams()},
    )
    await client.upsert(
        "items",
        points=[
            PointStruct(
                id=point_id,
                vector={
                    "dense": [10.0 - point_id],
                    "sparse": QdrantSparseVector(indices=[0], values=[10.0 - point_id]),
                },
                payload={"project": "p", "file": file, "at": {"file": file}, "tags": tags},
            )
            for point_id, file, tags in (
                (1, "a", ["x", "y"]),
                (2, "a", ["z"]),
                (3, "b", ["z"]),
                (4, "b", ["z"]),
            )
        ],
    )
    yield client
    await client.close()


def change_after_ranking(client: AsyncQdrantClient, payload: dict[str, Any]) -> None:
    """Let another writer change point 1 once the search has ranked it."""

    def late(read: Any) -> Any:
        async def call(*args: Any, **kwargs: Any) -> Any:
            await client.set_payload("items", payload, points=[1])
            return await read(*args, **kwargs)

        return call

    client.retrieve = late(client.retrieve)
    client.scroll = late(client.scroll)


PROJECT = FieldCondition(key="project", match=MatchValue(value="p"))
EITHER = Filter(
    should=[PROJECT, FieldCondition(key="project", match=MatchValue(value="q"))],
    must_not=[FieldCondition(key="file", match=MatchValue(value="secret"))],
)


@pytest.mark.parametrize(
    ("options", "change", "expected"),
    [
        ({"filter_conditions": [PROJECT]}, {"project": "other"}, [2, 3, 4]),
        ({"filter_conditions": [EITHER]}, {"project": "q"}, [1, 2, 3, 4]),
        ({"filter_conditions": [EITHER]}, {"file": "secret"}, [2, 3, 4]),
        ({"filter_conditions": [PROJECT], "group_by": "file"}, {"project": "other"}, [3]),
        ({"filter_conditions": [PROJECT], "group_by": "file"}, {"file": "b"}, [3]),
        ({"group_by": "file"}, {"file": "c"}, [3]),
        ({"group_by": "at.file"}, {"at": {"file": "c"}}, [3]),
        ({"group_by": "file"}, {"unrelated": True}, [1, 3]),
    ],
)
async def test_point_changed_after_ranking_must_still_match(
    corpus: AsyncQdrantClient, options: dict[str, Any], change: dict[str, Any], expected: list[int]
) -> None:
    before = await run_search(searcher(corpus), **options)
    assert [result.id for result in before] == ([1, 3] if "group_by" in options else [1, 2, 3, 4])
    scores = {result.id: result.score for result in before}

    change_after_ranking(corpus, change)
    results = await run_search(searcher(corpus), **options)
    assert [(result.id, result.score) for result in results] == [
        (point_id, scores[point_id]) for point_id in expected
    ]


@pytest.mark.parametrize("value", [1.0, True])
async def test_value_of_another_type_is_another_group(
    corpus: AsyncQdrantClient, value: object
) -> None:
    await corpus.set_payload("items", {"number": 1}, points=[1])
    assert [r.id for r in await run_search(searcher(corpus), group_by="number")] == [1]
    change_after_ranking(corpus, {"number": value})
    assert await run_search(searcher(corpus), group_by="number") == []


@pytest.mark.parametrize(("dense", "sparse"), [(0.0001, 0.0003), (1000, 1000.5), (1e9, 1e9 + 1)])
async def test_weights_that_differ_are_not_taken_as_equal(dense: float, sparse: float) -> None:
    client = AsyncMock()
    client.query_points.side_effect = [
        SimpleNamespace(points=[point(1, 0.9), point(2, 0.8)]),
        SimpleNamespace(points=[point(2, 0.9), point(1, 0.8)]),
    ]
    client.retrieve.return_value = [SimpleNamespace(id=i, payload={}) for i in (1, 2)]
    results = await run_search(searcher(client, dense, sparse))
    assert [(result.id, result.score) for result in results] == [
        (2, pytest.approx(dense / 12 + sparse / 11, rel=1e-12)),
        (1, pytest.approx(dense / 11 + sparse / 12, rel=1e-12)),
    ]


async def test_point_leaves_only_the_group_it_no_longer_belongs_to(
    corpus: AsyncQdrantClient,
) -> None:
    before = await run_search(searcher(corpus), group_by="tags")
    assert [result.id for result in before] == [1, 1, 2]  # Point 1 represents both x and y.
    change_after_ranking(corpus, {"tags": ["y"]})
    results = await run_search(searcher(corpus), group_by="tags")
    assert [result.id for result in results] == [1, 2]
