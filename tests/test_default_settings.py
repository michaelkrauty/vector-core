"""The default settings are read when first used, and no error about them shows a secret."""

import copy
import math
import os
import pickle
import subprocess
import sys
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from vector_core.settings import VectorCoreSettings, settings

SECRET = "sk-very-secret"
INVALID = {
    "VECTOR_DENSE_WEIGHT": "0",
    "VECTOR_SPARSE_WEIGHT": "0",
    "VECTOR_EMBEDDING_API_KEY": SECRET,
    "VECTOR_QDRANT_API_KEY": SECRET,
}


def run(code: str, **environment: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, **environment},
        capture_output=True,
        text=True,
        check=False,
    )


def test_environment_is_read_once_on_first_use() -> None:
    result = run(
        "import os\n"
        "from vector_core import EmbeddingClient, settings\n"
        "for value in '78':\n"
        "    os.environ['VECTOR_RRF_K'] = value\n"
        "    print(settings.rrf_k)\n"
    )
    assert (result.stdout, result.stderr) == ("7\n7\n", "")


def test_threads_that_use_the_settings_first_share_them() -> None:
    result = run(
        "import sys, threading, time\n"
        "from vector_core.settings import settings\n"
        "module, built = sys.modules['vector_core.settings'], []\n"
        "load = module.load_embedding_config\n"
        "def slow():\n"
        "    built.append(1)\n"
        "    time.sleep(0.2)\n"
        "    return load()\n"
        "module.load_embedding_config = slow\n"
        "threads = [threading.Thread(target=lambda: settings.rrf_k) for _ in range(4)]\n"
        "for thread in threads: thread.start()\n"
        "for thread in threads: thread.join()\n"
        "print(len(built))\n"
    )
    assert (result.stdout, result.stderr) == ("1\n", "")


def test_invalid_environment_fails_on_use_instead_of_import() -> None:
    result = run(
        "import vector_core.cli_commands\n"
        "from vector_core import EmbeddingClient, QdrantStorage, settings\n"
        "print('imported')\n"
        "settings.qdrant_url\n",
        **INVALID,
    )
    assert result.stdout == "imported\n"
    assert "At least one of dense_weight or sparse_weight must be > 0" in result.stderr
    assert SECRET not in result.stderr


@pytest.mark.parametrize("invalid", [{"dense_weight": 0, "sparse_weight": 0}, {"rrf_k": -1}])
def test_validation_errors_do_not_show_api_keys(invalid: dict[str, int]) -> None:
    with pytest.raises(ValidationError) as error:
        VectorCoreSettings(**invalid, embedding_api_key=SECRET, qdrant_api_key=SECRET)
    assert SECRET not in f"{error.value} {error.value!r}"
    assert SECRET not in repr(VectorCoreSettings(embedding_api_key=SECRET, qdrant_api_key=SECRET))


def test_default_settings_behave_like_the_settings_they_stand_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(settings, VectorCoreSettings)
    for read in (repr, str, dict, vars):
        assert read(settings) == read(settings.model_copy())
    original = settings.rrf_k
    with monkeypatch.context() as context:
        context.setattr(settings, "rrf_k", 1)
        assert settings.rrf_k == 1
    assert settings.rrf_k == original
    with patch.object(settings, "rrf_k", 2):
        assert settings.rrf_k == 2
    assert settings.rrf_k == original


@pytest.mark.parametrize(
    "duplicate", [copy.copy, copy.deepcopy, lambda value: pickle.loads(pickle.dumps(value))]
)
def test_copy_of_the_default_settings_is_independent(duplicate: Callable[[Any], Any]) -> None:
    clone = duplicate(settings)
    assert type(clone) is VectorCoreSettings
    assert clone == settings
    clone.rrf_k += 1
    assert clone.rrf_k == settings.rrf_k + 1


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -1.0])
@pytest.mark.parametrize(
    "field",
    [
        "dense_weight",
        "sparse_weight",
        "cache_max_size_gb",
        "file_lock_timeout",
        "global_vocab_cache_ttl",
        "circuit_breaker_reset_seconds",
        "embedding_document_retry_timeout_seconds",
        "embedding_query_retry_timeout_seconds",
        "bm25_k1",
        "bm25_b",
    ],
)
def test_float_settings_must_be_finite_and_nonnegative(field: str, value: float) -> None:
    with pytest.raises(ValidationError, match=f"{field} must be a finite number"):
        VectorCoreSettings(**{field: value})


def test_bm25_length_normalization_is_a_fraction() -> None:
    assert [VectorCoreSettings(bm25_b=b).bm25_b for b in (0, 1)] == [0, 1]
    with pytest.raises(ValidationError, match="between 0 and 1"):
        VectorCoreSettings(bm25_b=1.01)
