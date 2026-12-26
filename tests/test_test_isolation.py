"""A normal test run must not inherit a developer's database or service credentials."""

import os
import subprocess
import sys
from pathlib import Path


def test_bootstrap_ignores_ambient_services_and_storage(tmp_path: Path) -> None:
    env = {
        **os.environ,
        "VECTOR_CACHE_DIR": str(tmp_path),
        "VECTOR_SHARED_DATA_DIR": str(tmp_path),
        "VECTOR_QDRANT_URL": "https://example.invalid",
        "VECTOR_EMBEDDING_URL": "https://example.invalid",
        "VECTOR_COLLECTION_NAME": "important",
        "VECTOR_QDRANT_API_KEY": "unused",
        "VECTOR_EMBEDDING_API_KEY": "unused",
        "vector_qdrant_api_key": "unused",
        "Vector_Embedding_Api_Key": "unused",
        "vector_collection_name": "important",
        "vector_cache_dir": str(tmp_path),
        "Vector_Shared_Data_Dir": str(tmp_path),
        "vector_qdrant_url": "https://example.invalid",
        "VECTOR_EMBEDDING_TOKENIZER_PATH": str(tmp_path / "missing.json"),
        "http_proxy": "https://example.invalid",
    }
    env.pop("VECTOR_CORE_TEST_QDRANT_URL", None)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
from tests.conftest import settings
from tests.integration.conftest import requires_qdrant
from vector_core.paths import get_cache_dir

assert requires_qdrant.args[0]
assert 'http_proxy' not in os.environ
assert settings.qdrant_url == settings.embedding_url == 'http://127.0.0.1:1'
assert settings.collection_name is settings.qdrant_api_key is settings.embedding_api_key is None
assert settings.embedding_tokenizer_path is None
assert get_cache_dir() == settings.cache_dir
for path in (settings.cache_dir, settings.shared_data_dir):
    path.mkdir(exist_ok=True, parents=True)
    (path / 'test').touch()
""",
        ],
        check=True,
        env=env,
    )
    assert not list(tmp_path.iterdir())
