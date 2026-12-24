"""Shared glossary system for MCP servers.

Provides:
- GlossaryStore: SQLite-based storage for glossary entries
- GlossaryIndexer: Qdrant indexing with GlobalVocabulary sparse vectors
- GlossaryEntry: Data model for entries
"""

from typing import TYPE_CHECKING

from vector_core._lazy import lazy_exports

if TYPE_CHECKING:
    from vector_core.glossary.indexer import GlossaryIndexer
    from vector_core.glossary.models import (
        GlossaryEntry,
        GlossaryEntrySummary,
        GlossaryError,
        GlossaryNotFoundError,
        TermExistsError,
    )
    from vector_core.glossary.store import GlossaryStore

__getattr__, __dir__ = lazy_exports(
    __name__,
    {
        "vector_core.glossary.indexer": ("GlossaryIndexer",),
        "vector_core.glossary.models": (
            "GlossaryEntry",
            "GlossaryEntrySummary",
            "GlossaryError",
            "GlossaryNotFoundError",
            "TermExistsError",
        ),
        "vector_core.glossary.store": ("GlossaryStore",),
    },
)

__all__ = [
    "GlossaryStore",
    "GlossaryIndexer",
    "GlossaryEntry",
    "GlossaryEntrySummary",
    "GlossaryError",
    "GlossaryNotFoundError",
    "TermExistsError",
]
