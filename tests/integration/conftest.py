"""Fixtures for integration tests."""

import hashlib
import os
from uuid import uuid4

import pytest

from vector_core.embeddings.sparse import SparseVector
from vector_core.storage.qdrant import QdrantStorage


def generate_uuid_point_id(key: str) -> str:
    """Generate deterministic UUID from key for Qdrant compatibility."""
    # Create a UUID from the SHA256 hash (use first 32 hex chars for UUID)
    hash_val = hashlib.sha256(key.encode()).hexdigest()[:32]
    # Format as UUID
    return f"{hash_val[:8]}-{hash_val[8:12]}-{hash_val[12:16]}-{hash_val[16:20]}-{hash_val[20:32]}"


# Never probe a developer's database during collection. If a test server was
# explicitly requested, let an unreachable server fail the run, not skip it.
_test_url = os.environ.get("VECTOR_CORE_TEST_QDRANT_URL")
requires_qdrant = pytest.mark.skipif(not _test_url, reason="Set VECTOR_CORE_TEST_QDRANT_URL")


@pytest.fixture
def test_collection_name():
    """Generate unique test collection name."""
    return f"test_{uuid4().hex[:12]}"


@pytest.fixture
async def qdrant_storage():
    """Create QdrantStorage instance for testing."""
    if not _test_url:
        pytest.skip("Set VECTOR_CORE_TEST_QDRANT_URL to a disposable test server")
    storage = QdrantStorage(
        url=_test_url,
        embedding_dim=128,  # Small dimension for fast tests
    )
    try:
        yield storage
    finally:
        await storage.close()


@pytest.fixture
async def test_collection(qdrant_storage, test_collection_name):
    """Create a test collection and clean up after."""
    await qdrant_storage.create_collection(test_collection_name, dense_dim=128)
    yield test_collection_name
    # Cleanup
    try:
        await qdrant_storage.delete_collection(test_collection_name)
    except Exception:
        pass  # Ignore cleanup errors


@pytest.fixture
def sample_dense_vector():
    """Sample dense vector for testing."""
    return [0.1] * 128


@pytest.fixture
def sample_sparse_vector():
    """Sample sparse vector for testing."""
    return SparseVector(
        indices=[0, 5, 10, 15],
        values=[0.5, 0.3, 0.2, 0.1],
    )


@pytest.fixture
def sample_payload():
    """Sample payload for testing."""
    return {
        "type": "test",
        "path": "test/file.py",
        "content": "Test content for testing",
    }
