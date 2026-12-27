"""How long, and for which failures, a request is retried."""

import asyncio
import math
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import vector_core
from vector_core.embeddings.client import (
    EmbeddingClient,
    EmbeddingInputRejectedError,
    SyncEmbeddingClient,
)
from vector_core.embeddings.media import MultimodalInput, TextPart
from vector_core.errors import (
    CircuitBreakerOpenError,
    EmbeddingServiceError,
    EmbeddingUnavailableError,
)
from vector_core.settings import VectorCoreSettings

Build = Callable[..., tuple[EmbeddingClient, list[httpx.Request]]]


class Clock:
    """Time that passes only while the client waits or a scripted attempt runs."""

    def __init__(self) -> None:
        self.now = 100.0
        self.waits: list[float] = []
        self.oversleep = 0.0

    async def sleep(self, delay: float) -> None:
        self.waits.append(delay)
        self.now += delay + self.oversleep


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    module = "vector_core.embeddings.client"
    monkeypatch.setattr(f"{module}.asyncio.sleep", clock.sleep)
    monkeypatch.setattr(f"{module}.time", SimpleNamespace(monotonic=lambda: clock.now))
    return clock


@pytest.fixture
async def scripted_client(tmp_path: Path, clock: Clock) -> AsyncIterator[Build]:
    """Build clients whose requests end as scripted: by a status, a response or an error."""
    clients: list[EmbeddingClient] = []

    def build(
        script: list[object], *, attempt_duration: float = 0.0, **options: Any
    ) -> tuple[EmbeddingClient, list[httpx.Request]]:
        requests: list[httpx.Request] = []
        remaining = iter(script)

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            clock.now += attempt_duration
            item = next(remaining)
            if isinstance(item, type) and issubclass(item, httpx.RequestError):
                raise item("transport failure", request=request)
            if isinstance(item, httpx.Response):
                return item
            return httpx.Response(int(item), json={"data": [{"index": 0, "embedding": [1.0, 2.0]}]})

        client = EmbeddingClient(
            base_url="http://example.test",
            model="model",
            dim=2,
            profile="raw",
            global_concurrency=0,
            cache_path=tmp_path / f"cache-{len(clients)}",
            **options,
        )
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        clients.append(client)
        return client, requests

    yield build
    for client in clients:
        await client.close()


async def test_backoff_doubles_up_to_a_cap_within_the_budget(
    scripted_client: Build, clock: Clock
) -> None:
    client, requests = scripted_client([503] * 8, document_retry_timeout=95)
    with pytest.raises(EmbeddingUnavailableError):
        await client.embed_batch(["text"])
    assert len(requests) == 8
    assert clock.waits == [1, 2, 4, 8, 16, 30, 30]


async def test_connect_timeout_is_capped(tmp_path: Path) -> None:
    async with EmbeddingClient(
        base_url="http://example.test",
        model="model",
        dim=2,
        global_concurrency=0,
        cache_path=tmp_path / "cache",
        timeout=60,
    ) as client:
        http_client = await client._get_client()
        assert http_client.timeout.connect == 5
        assert http_client.timeout.read == 60


def test_retry_budget_defaults_and_constructor_forwarding(tmp_path: Path) -> None:
    assert (
        VectorCoreSettings.model_fields["embedding_document_retry_timeout_seconds"].default == 600
    )
    assert VectorCoreSettings.model_fields["embedding_query_retry_timeout_seconds"].default == 5
    options = {"document_retry_timeout": 19, "query_retry_timeout": 3}
    client = EmbeddingClient(**options)
    assert (client.document_retry_timeout, client.query_retry_timeout) == (19, 3)
    with SyncEmbeddingClient(cache_path=tmp_path / "sync", **options) as sync:
        assert (sync._client.document_retry_timeout, sync._client.query_retry_timeout) == (19, 3)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -1])
@pytest.mark.parametrize("name", ["document_retry_timeout", "query_retry_timeout"])
def test_client_rejects_an_unusable_budget(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=f"{name} must be a finite number"):
        EmbeddingClient(**{name: value})


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectError,
        httpx.ReadError,
        httpx.RemoteProtocolError,
        httpx.ReadTimeout,
        429,
        502,
        503,
        504,
    ],
)
async def test_transient_failure_retries_once(
    failure: object, scripted_client: Build, clock: Clock
) -> None:
    client, requests = scripted_client([failure, 200], document_retry_timeout=2)
    assert await client.embed_batch(["text"]) == [[1.0, 2.0]]
    assert len(requests) == 2
    assert clock.waits == [1]


@pytest.mark.parametrize("status", [400, 401, 404, 500, 501])
async def test_nontransient_status_is_not_retried(
    status: int, scripted_client: Build, clock: Clock
) -> None:
    client, requests = scripted_client([status], document_retry_timeout=20)
    expected = EmbeddingInputRejectedError if status == 400 else EmbeddingServiceError
    with pytest.raises(expected) as caught:
        await client.embed_batch(["text"])
    assert not isinstance(caught.value, EmbeddingUnavailableError)
    assert len(requests) == 1
    assert clock.waits == []


async def test_query_500_is_unavailable_without_retry(scripted_client: Build, clock: Clock) -> None:
    client, requests = scripted_client([500], query_retry_timeout=20)
    with pytest.raises(EmbeddingUnavailableError):
        await client.embed_batch(["text"], role="query")
    assert len(requests) == 1
    assert clock.waits == []


async def test_document_500_is_unavailable_once_it_opens_the_circuit(
    scripted_client: Build, clock: Clock
) -> None:
    client, requests = scripted_client([500] * 6, document_retry_timeout=600)
    unavailable = []
    for _ in range(6):
        with pytest.raises(EmbeddingServiceError) as caught:
            await client.embed_batch(["text"])
        unavailable.append(isinstance(caught.value, EmbeddingUnavailableError))
    assert client._circuit_threshold == 5
    assert unavailable == [False] * 4 + [True] * 2
    assert len(requests) == 6
    assert clock.waits == [60]  # Only the request after the circuit opened waited for it.


@pytest.mark.parametrize("failure", [httpx.ReadError, 503])
@pytest.mark.parametrize("role", ["query", "document"])
async def test_exhausted_transport_and_gateway_are_unavailable(
    failure: object, role: str, scripted_client: Build, clock: Clock
) -> None:
    assert vector_core.EmbeddingUnavailableError is EmbeddingUnavailableError
    assert issubclass(EmbeddingUnavailableError, CircuitBreakerOpenError)
    client, requests = scripted_client([failure], document_retry_timeout=0, query_retry_timeout=0)
    with pytest.raises(CircuitBreakerOpenError) as caught:
        await client.embed_batch(["text"], role=role)
    assert isinstance(caught.value, EmbeddingUnavailableError)
    assert len(requests) == 1
    assert clock.waits == []


@pytest.mark.parametrize(("retry_after", "wait"), [("7", 7), ("0", 1)])
async def test_retry_after_is_a_minimum_delay(
    retry_after: str, wait: int, scripted_client: Build, clock: Clock
) -> None:
    client, requests = scripted_client(
        [httpx.Response(503, headers={"Retry-After": retry_after}), 200], document_retry_timeout=8
    )
    assert await client.embed_batch(["text"]) == [[1.0, 2.0]]
    assert len(requests) == 2
    assert clock.waits == [wait]


async def test_retry_does_not_start_wait_past_budget(scripted_client: Build, clock: Clock) -> None:
    client, requests = scripted_client([503, 503], document_retry_timeout=2.5)
    with pytest.raises(EmbeddingUnavailableError):
        await client.embed_batch(["text"])
    assert len(requests) == 2
    assert clock.waits == [1]


@pytest.mark.parametrize(("role", "expected"), [("query", [1]), ("document", [1, 2])])
async def test_each_role_uses_its_own_budget(
    role: str, expected: list[int], scripted_client: Build, clock: Clock
) -> None:
    client, requests = scripted_client(
        [503] * 4, document_retry_timeout=3.5, query_retry_timeout=1.5
    )
    with pytest.raises(EmbeddingUnavailableError):
        await client.embed_batch(["text"], role=role)
    assert len(requests) == len(expected) + 1
    assert clock.waits == expected


# The budget is a deadline


async def test_attempts_count_against_the_budget(scripted_client: Build, clock: Clock) -> None:
    client, requests = scripted_client([503, 503], document_retry_timeout=3.5, attempt_duration=0.4)
    with pytest.raises(EmbeddingUnavailableError):
        await client.embed_batch(["text"])
    assert len(requests) == 2
    assert clock.waits == [1]


async def test_no_retry_starts_after_oversleeping_the_deadline(
    scripted_client: Build, clock: Clock
) -> None:
    clock.oversleep = 10
    client, requests = scripted_client([503, 200], document_retry_timeout=5)
    with pytest.raises(EmbeddingUnavailableError, match="503"):
        await client.embed_batch(["text"])
    assert len(requests) == 1


async def test_no_retry_starts_after_waiting_past_the_deadline_for_a_slot(
    scripted_client: Build, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, requests = scripted_client([httpx.ReadError, 200], document_retry_timeout=105)
    queues = iter([100, 10])  # Even a long wait for the first attempt does not prevent it.

    @asynccontextmanager
    async def acquire(*, interactive: bool) -> AsyncIterator[None]:
        clock.now += next(queues)
        yield

    monkeypatch.setattr(client._request_limiter, "acquire", acquire)
    with pytest.raises(EmbeddingUnavailableError, match="ReadError"):
        await client.embed_batch(["text"])
    assert len(requests) == 1
    assert clock.waits == [1]


async def test_wait_for_a_slot_ends_with_the_budget(
    scripted_client: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, requests = scripted_client([503], document_retry_timeout=1.05)

    @asynccontextmanager
    async def acquire(*, interactive: bool) -> AsyncIterator[None]:
        if requests:  # Other processes hold every slot by then.
            await asyncio.Event().wait()
        yield

    monkeypatch.setattr(client._request_limiter, "acquire", acquire)
    async with asyncio.timeout(30):
        with pytest.raises(EmbeddingUnavailableError, match="503"):
            await client.embed_batch(["text"])
    assert len(requests) == 1


@pytest.mark.parametrize("role", ["query", "document"])
async def test_first_slot_wait_is_bounded_without_blame_on_the_backend(
    role: str, scripted_client: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, requests = scripted_client([], timeout=0.02)

    @asynccontextmanager
    async def acquire(*, interactive: bool) -> AsyncIterator[None]:
        await asyncio.Event().wait()
        yield

    monkeypatch.setattr(client._request_limiter, "acquire", acquire)
    async with asyncio.timeout(1):
        with pytest.raises(EmbeddingUnavailableError, match="slot"):
            await client.embed_single("text", role=role, retry_timeout=0)
    assert requests == []
    assert client._circuit_failure_count == 0


@pytest.mark.parametrize("role", ["query", "document"])
async def test_only_document_requests_wait_for_a_busy_backend_beyond_the_timeout(
    role: str, scripted_client: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, requests = scripted_client(
        [200], timeout=0.02, document_retry_timeout=60, query_retry_timeout=60
    )

    @asynccontextmanager
    async def acquire(*, interactive: bool) -> AsyncIterator[None]:
        free = asyncio.Event()
        asyncio.get_running_loop().call_later(0.2, free.set)
        await free.wait()
        client.timeout = 30
        yield

    monkeypatch.setattr(client._request_limiter, "acquire", acquire)
    if role == "query":
        with pytest.raises(EmbeddingUnavailableError, match="slot"):
            await client.embed_single("text", role=role)
    else:
        await client.embed_single("text", role=role)
    assert len(requests) == (role == "document")


@pytest.mark.parametrize("role", ["query", "document"])
async def test_attempt_timeout_bounds_the_whole_post_and_keeps_the_batch_intact(
    role: str, scripted_client: Build, clock: Clock
) -> None:
    client, _ = scripted_client([], timeout=0.02)
    bodies = []

    async def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content)
        await asyncio.Event().wait()
        raise AssertionError("The attempt must be cancelled")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client._client = http
        async with asyncio.timeout(1):
            with pytest.raises(EmbeddingUnavailableError, match="timed out"):
                await client.embed_batch(["a", "b"], role=role, retry_timeout=1.5)
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    assert clock.waits == [1]
    assert client._circuit_failure_count == 1


async def test_attempt_under_way_may_outlast_the_budget(
    scripted_client: Build, clock: Clock
) -> None:
    client, _ = scripted_client([], document_retry_timeout=1.05)
    statuses = iter([503, 200])

    async def respond(request: httpx.Request) -> httpx.Response:
        if (status := next(statuses)) == 200:
            answered = asyncio.Event()
            asyncio.get_running_loop().call_later(0.2, answered.set)
            await answered.wait()
        return httpx.Response(status, json={"data": [{"index": 0, "embedding": [1.0, 2.0]}]})

    client._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    assert await client.embed_batch(["text"]) == [[1.0, 2.0]]
    assert clock.waits == [1]


@pytest.mark.parametrize("statuses", [(500, 500), (400, 500), (422, 500), (413, 503), (401, 500)])
async def test_outage_is_raised_whichever_request_failed_first(
    statuses: tuple[int, int], scripted_client: Build
) -> None:
    client, requests = scripted_client(
        [*statuses], batch_size=1, concurrency=2, document_retry_timeout=0
    )
    client._circuit_threshold = 2 if statuses == (500, 500) else 1
    with pytest.raises(EmbeddingUnavailableError):
        await client.embed_all(["one", "two"])
    assert len(requests) == 2


async def test_request_that_waited_for_a_slot_heeds_an_outage_found_meanwhile(
    scripted_client: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, requests = scripted_client([200])

    @asynccontextmanager
    async def acquire(*, interactive: bool) -> AsyncIterator[None]:
        while client._circuit_open_until is None:
            client._record_failure()
        yield

    monkeypatch.setattr(client._request_limiter, "acquire", acquire)
    with pytest.raises(CircuitBreakerOpenError):
        await client.embed_single("text", role="query")
    assert requests == []


async def test_other_timeout_during_a_retry_is_not_taken_for_the_budget(
    scripted_client: Build,
) -> None:
    client, _ = scripted_client([], document_retry_timeout=60)
    attempts = []

    def respond(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(503)
        raise TimeoutError("something else")

    client._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with pytest.raises(EmbeddingServiceError, match="something else"):
        await client.embed_batch(["text"])
    assert len(attempts) == 2


# One call can replace the budget


ITEM = MultimodalInput((TextPart("text"),))
CALLS: dict[str, tuple[Any, ...]] = {
    "embed_batch": (["text"],),
    "embed_single": ("text",),
    "embed_single_cached": ("text",),
    "embed_all": (["text"],),
    "embed_multimodal": ([ITEM],),
    "embed_multimodal_single": (ITEM,),
    "embed_multimodal_cached": ([ITEM],),
    "embed_multimodal_single_cached": (ITEM,),
}


@pytest.mark.parametrize("method", CALLS)
async def test_call_replaces_the_budget_for_itself_only(
    method: str, scripted_client: Build, clock: Clock
) -> None:
    client, _ = scripted_client(
        [503] * 9, document_retry_timeout=7, supported_modalities=("text", "image")
    )
    identity = client.configured_identity()
    embed = getattr(client, method)
    with pytest.raises(EmbeddingUnavailableError):
        await embed(*CALLS[method], retry_timeout=1)
    assert clock.waits == [1]
    with pytest.raises(EmbeddingUnavailableError):
        await embed(*CALLS[method])
    assert clock.waits == [1, 1, 2, 4]
    assert client.configured_identity() == identity


async def test_call_keeps_its_role_with_its_own_budget(
    scripted_client: Build, clock: Clock
) -> None:
    client, _ = scripted_client([503] * 4, query_retry_timeout=0)
    with pytest.raises(EmbeddingUnavailableError):
        await client.embed_single("text", role="query", retry_timeout=3)
    assert clock.waits == [1, 2]


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -1])
@pytest.mark.parametrize("method", CALLS)
async def test_call_rejects_an_unusable_budget(
    method: str, value: float, scripted_client: Build
) -> None:
    client, requests = scripted_client([], supported_modalities=("text", "image"))
    with pytest.raises(ValueError, match="retry_timeout must be a finite number"):
        await getattr(client, method)(*CALLS[method], retry_timeout=value)
    assert requests == []


async def test_unusable_budget_is_rejected_even_if_no_request_is_needed(
    scripted_client: Build,
) -> None:
    client, _ = scripted_client(
        [200, 200], cache_namespace="n", supported_modalities=("text", "image")
    )
    calls: dict[str, tuple[Any, ...]] = {
        "embed_single_cached": ("text",),
        "embed_multimodal_cached": ([ITEM],),
    }
    for method, arguments in calls.items():  # Both are cached from here on.
        await getattr(client, method)(*arguments)
    calls |= {"embed_batch": ([],), "embed_all": ([],), "embed_multimodal": ([],)}
    for method, arguments in calls.items():
        with pytest.raises(ValueError, match="retry_timeout must be a finite number"):
            await getattr(client, method)(*arguments, retry_timeout=math.nan)


@pytest.mark.parametrize(
    "method", ["embed_batch", "embed_single", "embed_single_cached", "embed_all"]
)
def test_sync_client_passes_the_budget_on(method: str, tmp_path: Path) -> None:
    with SyncEmbeddingClient(dim=2, cache_path=tmp_path / "cache") as client:
        with pytest.raises(ValueError, match="retry_timeout must be a finite number"):
            getattr(client, method)(*CALLS[method], retry_timeout=-1)


# Open circuits


async def test_document_waits_for_open_circuit(scripted_client: Build, clock: Clock) -> None:
    client, requests = scripted_client([200], document_retry_timeout=6)
    client._circuit_open_until = clock.now + 5
    assert await client.embed_batch(["text"]) == [[1.0, 2.0]]
    assert len(requests) == 1
    assert clock.waits == [5]


async def test_document_does_not_wait_for_circuit_beyond_budget(
    scripted_client: Build, clock: Clock
) -> None:
    client, requests = scripted_client([], document_retry_timeout=4)
    client._circuit_open_until = clock.now + 5
    with pytest.raises(CircuitBreakerOpenError):
        await client.embed_batch(["text"])
    assert requests == []
    assert clock.waits == []


async def test_query_fails_immediately_on_open_circuit(
    scripted_client: Build, clock: Clock
) -> None:
    client, requests = scripted_client([], query_retry_timeout=10)
    client._circuit_open_until = clock.now + 5
    with pytest.raises(CircuitBreakerOpenError):
        await client.embed_batch(["text"], role="query")
    assert requests == []
    assert clock.waits == []
