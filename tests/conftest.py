"""Keep every test independent of the host's embedding profile config, and free of real waits."""

import os
from collections.abc import Iterator

import pytest

from vector_core.settings import clear_service_settings_cache, settings

os.environ["VECTOR_EMBEDDING_CONFIG"] = ""
# Clients under test fail at once; tests of retries pass a budget and replace asyncio.sleep.
os.environ["VECTOR_EMBEDDING_DOCUMENT_RETRY_TIMEOUT_SECONDS"] = "0"
os.environ["VECTOR_EMBEDDING_QUERY_RETRY_TIMEOUT_SECONDS"] = "0"
vars(settings)  # Read the environment now, before a test changes it.


@pytest.fixture(autouse=True)
def _isolate_embedding_config(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", "")
    clear_service_settings_cache()
    yield
    clear_service_settings_cache()
