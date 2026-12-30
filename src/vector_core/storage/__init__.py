"""Vector storage backends."""

from typing import TYPE_CHECKING

from vector_core._lazy import lazy_exports

if TYPE_CHECKING:
    from vector_core.storage.embedding_migration import (
        EmbeddingMigrationError,
        GenerationInfo,
        MigrationPlan,
        MigrationProgress,
        MigrationResult,
        list_embedding_generations,
        plan_embedding_migration,
        prune_embedding_generations,
        rollback_embedding_migration,
        run_embedding_migration,
    )
    from vector_core.storage.hash_registry import HashRegistry, RegistryEntry
    from vector_core.storage.hybrid import HybridSearcher, SearchResult
    from vector_core.storage.models import PayloadSchemaType
    from vector_core.storage.qdrant import (
        PayloadIndexSchema,
        PointId,
        QdrantConnectionError,
        QdrantStorage,
        generate_collection_name,
        generate_point_id,
        sparse_indices,
    )

__getattr__, __dir__ = lazy_exports(
    __name__,
    {
        "vector_core.storage.models": ("PayloadSchemaType",),
        "vector_core.storage.embedding_migration": (
            "EmbeddingMigrationError",
            "GenerationInfo",
            "MigrationPlan",
            "MigrationProgress",
            "MigrationResult",
            "list_embedding_generations",
            "plan_embedding_migration",
            "prune_embedding_generations",
            "rollback_embedding_migration",
            "run_embedding_migration",
        ),
        "vector_core.storage.hash_registry": ("HashRegistry", "RegistryEntry"),
        "vector_core.storage.hybrid": ("HybridSearcher", "SearchResult"),
        "vector_core.storage.qdrant": (
            "PayloadIndexSchema",
            "PointId",
            "QdrantConnectionError",
            "QdrantStorage",
            "generate_collection_name",
            "generate_point_id",
            "sparse_indices",
        ),
    },
)

__all__ = [
    "QdrantStorage",
    "QdrantConnectionError",
    "HybridSearcher",
    "SearchResult",
    "generate_collection_name",
    "generate_point_id",
    "sparse_indices",
    "PointId",
    "HashRegistry",
    "RegistryEntry",
    "PayloadSchemaType",
    "PayloadIndexSchema",
    "EmbeddingMigrationError",
    "GenerationInfo",
    "MigrationPlan",
    "MigrationProgress",
    "MigrationResult",
    "list_embedding_generations",
    "plan_embedding_migration",
    "prune_embedding_generations",
    "rollback_embedding_migration",
    "run_embedding_migration",
]
