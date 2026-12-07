"""Keep every test independent of the host's embedding profile config."""

import os
from collections.abc import Iterator

import pytest

# vector_core builds its default settings on import, before any fixture runs.
os.environ["VECTOR_EMBEDDING_CONFIG"] = ""


@pytest.fixture(autouse=True)
def _isolate_embedding_config(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from vector_core.settings import clear_service_settings_cache  # noqa: PLC0415

    monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", "")
    clear_service_settings_cache()
    yield
    clear_service_settings_cache()
