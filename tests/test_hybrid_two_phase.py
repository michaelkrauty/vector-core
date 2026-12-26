"""Hybrid ranking and payload retrieval tests."""

import asyncio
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
    return SimpleNamespace(id=point_id, version=0, score=score, payload=None)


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


@pytest.mark.parametrize("group_by", [None, "group"])
async def test_disabled_branches_do_not_connect(group_by: str | None) -> None:
    storage = MagicMock()
    storage._get_client = AsyncMock(side_effect=AssertionError("unexpected request"))
    search = HybridSearcher(storage, dense_weight=0, sparse_weight=0)
    assert await run_search(search, group_by=group_by) == []


@pytest.mark.parametrize("group_by", [None, "group"])
async def test_weighted_ties_use_id_before_cutoff(group_by: str | None) -> None:
    # Point 2 scores 11/11 at rank 1. Point 1 scores 12/12 at rank 2.
    client = AsyncMock()
    branches = [[point(2, 0.8)], [point(3, 0.9), point(1, 0.8)]]
    if group_by:
        client.query_points_groups.side_effect = [
            SimpleNamespace(groups=[SimpleNamespace(id=p.id, hits=[p]) for p in branch])
            for branch in branches
        ]
    else:
        client.query_points.side_effect = [SimpleNamespace(points=branch) for branch in branches]
    client.retrieve.return_value = [SimpleNamespace(id=i, payload={"group": i}) for i in (1, 2, 3)]

    results = await run_search(searcher(client, 11, 12), group_by=group_by, limit=2)
    assert [(r.id, r.score) for r in results] == [(3, 12 / 11), (1, 1.0)]
    client.retrieve.assert_awaited_once_with("items", ids=[3, 1], with_payload=True)


@pytest.mark.parametrize("group_by", [None, "group"])
async def test_failed_query_stops_its_sibling_before_returning(group_by: str | None) -> None:
    started, stopped, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def query(*args: Any, using: str, **kwargs: Any) -> None:
        if using == "dense":
            await started.wait()
            raise OSError("query failed")
        started.set()
        try:
            await release.wait()
        finally:
            await asyncio.sleep(0)
            stopped.set()

    client = AsyncMock()
    client.query_points.side_effect = client.query_points_groups.side_effect = query
    try:
        with pytest.raises(OSError, match="query failed"):
            await run_search(searcher(client), group_by=group_by)
        assert stopped.is_set()
    finally:
        release.set()


@pytest.mark.parametrize("group_by", [None, "group"])
async def test_search_timeout_drains_each_query_once(
    group_by: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    cleaning, release, cleaned = (asyncio.Event() for _ in range(3))

    async def query(*args: Any, using: str, **kwargs: Any) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            if using == "sparse":
                cleaning.set()
                await release.wait()
                cleaned.set()

    monkeypatch.setattr("vector_core.storage.hybrid.settings.search_timeout", 0.01)
    client = AsyncMock()
    client.query_points.side_effect = client.query_points_groups.side_effect = query
    task = asyncio.create_task(run_search(searcher(client), group_by=group_by))
    try:
        async with asyncio.timeout(5):
            await cleaning.wait()
            await asyncio.sleep(0)  # Let the dense query report cancellation to the parent.
            assert not task.done()
            release.set()
            with pytest.raises(TimeoutError, match="hybrid search timed out"):
                await task
            assert cleaned.is_set()
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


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


@pytest.mark.parametrize("weights", [(0.5, 0.5), (1, 0), (0, 1)])
async def test_server_ranking_needs_only_one_query_without_a_cutoff_tie(
    weights: tuple[float, float],
) -> None:
    client = AsyncMock()
    client.query_points.return_value = SimpleNamespace(points=[point(3, 1.0), point(1, 0.7)])
    results = await run_search(searcher(client, *weights), limit=1, prefetch_limit=50)
    assert [r.id for r in results] == [3]
    client.query_points.assert_awaited_once()
    assert client.query_points.await_args.kwargs["limit"] == 2
    assert client.query_points.await_args.kwargs.get("with_payload", True)
    client.retrieve.assert_not_awaited()


@pytest.mark.parametrize(("weights", "bound"), [((0.5, 0.5), 8), ((1, 0), 4), ((0, 1), 4)])
async def test_cutoff_tie_expands_scores_only_and_fetches_only_new_winners(
    weights: tuple[float, float], bound: int
) -> None:
    client = AsyncMock()
    first = point(9, 1.0)
    first.payload = {"value": 9}
    client.query_points.side_effect = [
        SimpleNamespace(points=[first, point(8, 0.5), point(7, 0.5)]),
        SimpleNamespace(points=[point(9, 1.0), point(8, 0.5), point(7, 0.5), point(1, 0.5)]),
    ]
    client.retrieve.return_value = [SimpleNamespace(id=1, payload={"value": 1})]
    results = await run_search(searcher(client, *weights), limit=2, prefetch_limit=4)
    assert [(r.id, r.payload) for r in results] == [(9, {"value": 9}), (1, {"value": 1})]
    probe, expanded = [call.kwargs for call in client.query_points.await_args_list]
    assert probe["limit"] == 3
    assert expanded == {**probe, "limit": bound, "with_payload": False}
    client.retrieve.assert_awaited_once_with("items", ids=[1], with_payload=True)


async def test_cutoff_tie_rechecks_filter_for_changed_or_new_winners() -> None:
    client = AsyncMock()
    changed = point(9, 1.0)
    changed.version = 1
    client.query_points.side_effect = [
        SimpleNamespace(points=[point(9, 1.0), point(8, 0.5), point(7, 0.5)]),
        SimpleNamespace(points=[changed, point(8, 0.5), point(7, 0.5), point(1, 0.5)]),
    ]
    # Point 9 changed during expansion and point 1 no longer matches at payload read time.
    client.scroll.return_value = ([SimpleNamespace(id=9, payload={"value": "new"})], None)
    results = await run_search(
        searcher(client, 1, 0), limit=2, prefetch_limit=4, filter_conditions=[PROJECT]
    )
    assert [(r.id, r.payload) for r in results] == [(9, {"value": "new"})]
    selected, condition = client.scroll.await_args.kwargs["scroll_filter"].must
    assert selected.has_id == [9, 1]
    assert condition.must == [PROJECT]
    client.retrieve.assert_not_awaited()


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


@pytest.mark.parametrize("weights", [(0.5, 0.5), (1, 0), (0, 1)])
async def test_server_ranked_ties_use_id_before_cutoff(
    corpus: AsyncQdrantClient, weights: tuple[float, float]
) -> None:
    # Opposite branch ranks tie under RRF. Single-branch queries tie on raw scores.
    fused = weights[0] == weights[1]
    await corpus.upsert(
        "items",
        points=[
            PointStruct(
                id=i,
                vector={
                    "dense": [3.0 - i if fused else 1.0],
                    "sparse": QdrantSparseVector(indices=[0], values=[float(i) if fused else 1.0]),
                },
                payload={"file": "a", "value": i},
            )
            for i in (1, 2)
        ],
    )
    search = searcher(corpus, *weights)
    condition = FieldCondition(key="file", match=MatchValue(value="a"))
    options = {"prefetch_limit": 2, "filter_conditions": [condition]}
    first = await run_search(search, limit=1, **options)
    both = await run_search(search, limit=2, **options)
    assert [r.id for r in both] == [1, 2]
    assert both[0].score == both[1].score
    assert first == both[:1]
    assert first[0].payload["value"] == 1
    if fused:
        # With disjoint prefetches, both top-ranked points belong to the fused window.
        result = await run_search(search, limit=1, prefetch_limit=1, filter_conditions=[condition])
        assert [r.id for r in result] == [1]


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


@pytest.mark.parametrize("filtered", [False, True])
async def test_shared_group_representative_is_fetched_once(
    corpus: AsyncQdrantClient, filtered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    method = "scroll" if filtered else "retrieve"
    read = AsyncMock(wraps=getattr(corpus, method))
    monkeypatch.setattr(corpus, method, read)
    results = await run_search(
        searcher(corpus), group_by="tags", filter_conditions=[PROJECT] if filtered else None
    )
    assert [r.id for r in results] == [1, 1, 2]
    read.assert_awaited_once()
    kwargs = read.await_args.kwargs
    if filtered:
        assert kwargs["scroll_filter"].must[0].has_id == [1, 2]
        assert kwargs["limit"] == 2
    else:
        assert kwargs["ids"] == [1, 2]
