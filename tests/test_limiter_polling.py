import asyncio
from pathlib import Path
from types import SimpleNamespace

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
        monkeypatch.setattr(limiter_module, "time", SimpleNamespace(monotonic=lambda: 0.0))
        monkeypatch.setattr(limiter_module.asyncio, "sleep", stop)
        with pytest.raises(asyncio.CancelledError):
            async with limiter.acquire(interactive=interactive):
                pytest.fail("slot was occupied")
    assert observed == [interval]


async def test_document_request_polls_more_often_the_longer_it_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    limiter = GlobalRequestLimiter(1, "scope", tmp_path)
    clock = SimpleNamespace(now=0.0, monotonic=lambda: clock.now)
    waits = iter([1.0, 4.0, 1000.0])
    observed: list[float] = []

    async def poll(delay: float) -> None:
        observed.append(delay)
        clock.now = next(waits, None)
        if clock.now is None:
            raise asyncio.CancelledError

    async with limiter.acquire():
        monkeypatch.setattr(limiter_module, "time", clock)
        monkeypatch.setattr(limiter_module.asyncio, "sleep", poll)
        with pytest.raises(asyncio.CancelledError):
            async with limiter.acquire():
                pytest.fail("slot was occupied")
    assert observed == pytest.approx([0.05, 0.025, 0.01, 0.005])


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


async def test_document_requests_of_one_limiter_are_served_in_order(tmp_path: Path) -> None:
    limiter = GlobalRequestLimiter(1, "scope", tmp_path)
    order: list[int] = []

    async def request(number: int) -> None:
        async with limiter.acquire():
            order.append(number)
            await asyncio.sleep(0.03)

    async with limiter.acquire():
        waiters = []
        for number in range(8):
            waiters.append(asyncio.create_task(request(number)))
            await asyncio.sleep(0)
        waiters[2].cancel()
        await asyncio.sleep(0)
    # The slot is free, but whoever comes now is behind those who wait already.
    waiters.append(asyncio.create_task(request(8)))
    async with asyncio.timeout(30):
        await asyncio.gather(*waiters, return_exceptions=True)
    assert order == [0, 1, 3, 4, 5, 6, 7, 8]


def test_waiting_line_does_not_bind_a_limiter_to_one_event_loop(tmp_path: Path) -> None:
    limiter = GlobalRequestLimiter(1, "scope", tmp_path)

    async def contend() -> int:
        async def request() -> int:
            async with limiter.acquire():
                await asyncio.sleep(0)
                return 1

        return sum(await asyncio.gather(*(request() for _ in range(3))))

    assert [asyncio.run(contend()) for _ in range(2)] == [3, 3]
