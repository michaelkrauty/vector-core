"""Distinct-group retrieval and rank-based representative selection."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from qdrant_client.models import (
    Distance,
    FieldCondition,
    GroupsResult,
    MatchValue,
    PointGroup,
    PointStruct,
    ScoredPoint,
    SparseVectorParams,
    VectorParams,
)

from tests.memory import MemoryClient
from vector_core.embeddings.sparse import SparseVector
from vector_core.storage.hybrid import HybridSearcher, _group_values, settings


def group(key, point_id, score=1.0, **payload):
    payload["file"] = key
    return PointGroup(
        id=key,
        hits=[ScoredPoint(id=point_id, version=0, score=score, payload=payload)],
    )


def payload_scroll(condition, *results):
    """scroll() over the points the grouped results represent, by ID and the search's filter."""
    hits = {hit.id: hit for result in results for group in result.groups for hit in group.hits}

    async def scroll(collection, scroll_filter, limit, with_payload):
        assert with_payload is True
        selected, query_filter = scroll_filter.must
        assert query_filter.must == [condition]
        assert limit == len(selected.has_id)
        return [hits[point_id] for point_id in selected.has_id], None

    return scroll


def searcher_with(client, **kwargs):
    storage = Mock()
    storage._get_client = AsyncMock(return_value=client)
    return HybridSearcher(storage, **kwargs)


async def test_grouped_retrieval_avoids_chunk_starvation():
    """Even a document dominating point ranks cannot consume the group budget."""
    client = MemoryClient()
    try:
        await client.create_collection(
            "chunks",
            vectors_config={"dense": VectorParams(size=2, distance=Distance.DOT)},
            sparse_vectors_config={"sparse": SparseVectorParams()},
        )
        await client.upsert(
            "chunks",
            points=[
                PointStruct(id=i, vector={"dense": [100.0 - i, 1.0]}, payload={"file": "large"})
                for i in range(20)
            ]
            + [
                PointStruct(id=20, vector={"dense": [2.0, 1.0]}, payload={"file": "small"}),
                PointStruct(id=21, vector={"dense": [1.0, 1.0]}, payload={"file": "tiny"}),
            ],
        )
        searcher = searcher_with(client, dense_weight=1, sparse_weight=0)
        results = await searcher.search(
            "chunks",
            [1.0, 0.0],
            SparseVector(indices=[], values=[]),
            group_by="file",
            limit=3,
            prefetch_limit=1,
        )
        assert [result.payload["file"] for result in results] == ["large", "small", "tiny"]
        assert [result.id for result in results] == [0, 20, 21]
    finally:
        await client.close()


@pytest.mark.parametrize("weights", [(0.5, 0.5), (0.2, 0.8)])
async def test_group_fusion_and_best_representative(weights):
    dense = GroupsResult(
        groups=[
            group("a", 10, title="dense a"),
            group("b", 11, title="dense b"),
        ]
    )
    sparse = GroupsResult(
        groups=[
            group("b", 20, score=900, title="sparse b"),
            group("a", 21, score=1000, title="sparse a"),
        ]
    )
    client = Mock()
    condition = FieldCondition(key="project", match=MatchValue(value="test"))
    client.query_points_groups = AsyncMock(side_effect=[dense, sparse])
    client.scroll = payload_scroll(condition, dense, sparse)
    client.query_points = AsyncMock()
    searcher = searcher_with(client, dense_weight=weights[0], sparse_weight=weights[1])
    results = await searcher.search(
        "chunks",
        [1.0],
        SparseVector(indices=[2], values=[3.0]),
        group_by="file",
        limit=2,
        prefetch_limit=5,
        filter_conditions=[condition],
    )
    assert len(results) == 2
    by_id = {result.id: result for result in results}
    assert by_id[20].payload == {"title": "sparse b", "file": "b"}
    assert by_id[20].score == pytest.approx(weights[0] / 62 + weights[1] / 61)
    a_id = 10 if weights[0] == weights[1] else 21
    assert by_id[a_id].score == pytest.approx(weights[0] / 61 + weights[1] / 62)
    assert by_id[a_id].payload["title"] == ("dense a" if a_id == 10 else "sparse a")
    if weights[1] > weights[0]:
        assert results[0].id == 20
    assert [call.kwargs["using"] for call in client.query_points_groups.await_args_list] == [
        "dense",
        "sparse",
    ]
    assert all(call.kwargs["limit"] == 5 for call in client.query_points_groups.await_args_list)
    assert all(
        call.kwargs["query_filter"].must == [condition]
        for call in client.query_points_groups.await_args_list
    )
    client.query_points.assert_not_called()


@pytest.mark.parametrize(
    "using,weights",
    [
        ("dense", (1.0, 0.0)),
        ("sparse", (0.0, 1.0)),
        ("sparse", (-1.0, 1.0)),
    ],
)
async def test_grouped_one_sided_filter_and_limit(using, weights):
    client = Mock()
    condition = FieldCondition(key="project", match=MatchValue(value="test"))
    found = GroupsResult(groups=[group("a", 7)])
    client.query_points_groups = AsyncMock(return_value=found)
    client.scroll = payload_scroll(condition, found)
    searcher = searcher_with(client, dense_weight=weights[0], sparse_weight=weights[1])
    results = await searcher.search(
        "chunks",
        [1.0],
        SparseVector(indices=[2], values=[3.0]),
        group_by="file",
        limit=4,
        prefetch_limit=2,
        filter_conditions=[condition],
    )
    assert results[0].id == 7
    assert results[0].score == pytest.approx(1 / 61)
    client.query_points_groups.assert_awaited_once()
    call = client.query_points_groups.await_args
    assert call.args == ("chunks",)
    assert call.kwargs["using"] == using
    assert call.kwargs["group_by"] == "file"
    assert call.kwargs["group_size"] == 1
    assert call.kwargs["limit"] == 4
    assert call.kwargs["query_filter"].must == [condition]
    assert call.kwargs["with_payload"] is False
    if using == "dense":
        assert call.kwargs["query"] == [1.0]
    else:
        assert call.kwargs["query"].indices == [2]
        assert call.kwargs["query"].values == [3.0]


async def test_grouped_both_disabled_skip_queries():
    client = Mock()
    client.query_points_groups = AsyncMock()
    searcher = searcher_with(client, dense_weight=0, sparse_weight=0)
    assert (
        await searcher.search(
            "chunks",
            [],
            SparseVector(indices=[], values=[]),
            group_by="file",
        )
        == []
    )
    client.query_points_groups.assert_not_called()


@pytest.mark.parametrize("keys", [(1, "1"), ("1", 1)])
async def test_group_ties_distinguish_numeric_and_string_keys(keys):
    groups = [group(key, 10 if key == 1 else 20) for key in keys]
    client = AsyncMock()
    client.query_points_groups.return_value = GroupsResult(groups=groups)
    client.retrieve.return_value = [g.hits[0] for g in groups]
    searcher = searcher_with(client, dense_weight=1, sparse_weight=0)
    results = await searcher.search(
        "chunks", [1.0], SparseVector(indices=[], values=[]), group_by="file", limit=1
    )
    assert [r.id for r in results] == [10]


async def test_grouped_timeout_cancels_branches_and_preserves_context(monkeypatch):
    monkeypatch.setattr(settings, "search_timeout", 0.01)
    cancelled = []

    async def blocked(*args, **kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(kwargs["using"])

    client = Mock()
    client.query_points_groups = AsyncMock(side_effect=blocked)
    searcher = searcher_with(client, dense_weight=0.5, sparse_weight=0.5)
    with pytest.raises(TimeoutError, match="Grouped hybrid search.*group_by='file'"):
        await searcher.search(
            "chunks",
            [1.0],
            SparseVector(indices=[2], values=[3.0]),
            group_by="file",
        )
    assert sorted(cancelled) == ["dense", "sparse"]


def test_group_keys_in_nested_arrays():
    payload = {"items": [{"a.b": [1, 2]}, {"a.b": [3]}]}
    assert _group_values(payload, 'items[]."a.b"') == [1, 2, 3]
    assert _group_values(payload, 'items[0]."a.b"[1]') == [2]
    assert _group_values(payload, 'items[2]."a.b"') == []
