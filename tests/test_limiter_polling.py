import asyncio
from pathlib import Path

import pytest

from vector_core.embeddings import limiter as limiter_module
from vector_core.embeddings.limiter import GlobalRequestLimiter


@pytest.mark.parametrize(("interactive", "interval"), [(True, 0.005), (False, 0.05)])
async def test_waiter_polls_at_role_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interactive: bool, interval: float
) -> None:
    limiter = GlobalRequestLimiter(1, "scope", tmp_path)
    observed: list[float] = []

    async def stop(delay: float) -> None:
        observed.append(delay)
        raise asyncio.CancelledError

    async with limiter.acquire():
        monkeypatch.setattr(limiter_module.asyncio, "sleep", stop)
        with pytest.raises(asyncio.CancelledError):
            async with limiter.acquire(interactive=interactive):
                pytest.fail("slot was occupied")
    assert observed == [interval]


@pytest.mark.parametrize("query_first", [False, True])
async def test_waiting_query_takes_slot_before_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, query_first: bool
) -> None:
    limiter = GlobalRequestLimiter(1, "scope", tmp_path)
    document_waiting = asyncio.Event()
    query_waiting = asyncio.Event()
    wake_document = asyncio.Event()
    wake_query = asyncio.Event()
    order: list[str] = []

    original_sleep = asyncio.sleep

    async def poll(delay: float) -> None:
        if delay == 0.005:
            query_waiting.set()
            await wake_query.wait()
        else:
            document_waiting.set()
            await wake_document.wait()
        await original_sleep(0)

    async def request(interactive: bool) -> None:
        async with limiter.acquire(interactive=interactive):
            order.append("query" if interactive else "document")

    async with limiter.acquire():
        monkeypatch.setattr(limiter_module.asyncio, "sleep", poll)
        first = asyncio.create_task(request(query_first))
        await asyncio.wait_for((query_waiting if query_first else document_waiting).wait(), 5)
        second = asyncio.create_task(request(not query_first))
        await asyncio.wait_for((document_waiting if query_first else query_waiting).wait(), 5)
    try:
        wake_document.set()
        wake_query.set()
        await asyncio.wait_for(asyncio.gather(first, second), 5)
        assert order == ["query", "document"]
    finally:
        first.cancel()
        second.cancel()
        await asyncio.gather(first, second, return_exceptions=True)
