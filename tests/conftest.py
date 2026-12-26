"""Keep tests independent of the host's services, profiles and persistent data."""

import os
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from vector_core.settings import clear_service_settings_cache, settings

# Settings match names without regard to case. A second spelling can override
# even a value assigned here, including a service key or a persistent path.
for key in list(os.environ):
    if key == "VECTOR_CORE_TEST_QDRANT_URL":
        continue
    name = key.upper()
    if name.startswith("VECTOR_") or name in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}:
        del os.environ[key]

_state = TemporaryDirectory(prefix="vector-core-tests-")
os.environ["VECTOR_CACHE_DIR"] = str(Path(_state.name) / "cache")
os.environ["VECTOR_SHARED_DATA_DIR"] = str(Path(_state.name) / "shared")
os.environ["VECTOR_EMBEDDING_URL"] = "http://127.0.0.1:1"
os.environ["VECTOR_QDRANT_URL"] = "http://127.0.0.1:1"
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
