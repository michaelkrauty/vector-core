"""Embedding generation and caching."""

from vector_core.embeddings.cache import EmbeddingCache
from vector_core.embeddings.client import (
    EmbeddingClient,
    EmbeddingInputRejectedError,
    EmbeddingInputTooLongError,
    EmbeddingModalityError,
    EmbeddingRequestTooLargeError,
    EmbeddingServiceError,
    EmbeddingSpan,
    SyncEmbeddingClient,
)
from vector_core.embeddings.global_vocab import GlobalVocabulary
from vector_core.embeddings.identity import EmbeddingIdentity
from vector_core.embeddings.limiter import GlobalRequestLimiter
from vector_core.embeddings.media import (
    EMBEDDING_DORMANT_KEY,
    EMBEDDING_SOURCE_KEY,
    ImagePart,
    MediaStore,
    MediaStoreGCResult,
    MultimodalInput,
    NormalizedImage,
    TextPart,
    build_embedding_source,
    extract_media_shas,
    normalize_image,
    parse_embedding_source,
)
from vector_core.embeddings.sparse import SparseVector, SparseVectorizer
from vector_core.embeddings.tokenization import (
    DEFAULT_STOP_TOKENS,
    default_tokenize,
    levenshtein_distance,
    levenshtein_similarity,
)

__all__ = [
    "EmbeddingClient",
    "EmbeddingInputRejectedError",
    "EmbeddingSpan",
    "EmbeddingInputTooLongError",
    "EmbeddingRequestTooLargeError",
    "SyncEmbeddingClient",
    "EmbeddingServiceError",
    "EmbeddingCache",
    "EmbeddingIdentity",
    "GlobalRequestLimiter",
    "SparseVectorizer",
    "SparseVector",
    "GlobalVocabulary",
    # Multimodal inputs
    "EmbeddingModalityError",
    "TextPart",
    "ImagePart",
    "MultimodalInput",
    "NormalizedImage",
    "MediaStore",
    "MediaStoreGCResult",
    "normalize_image",
    "build_embedding_source",
    "parse_embedding_source",
    "extract_media_shas",
    "EMBEDDING_SOURCE_KEY",
    "EMBEDDING_DORMANT_KEY",
    # Tokenization utilities
    "DEFAULT_STOP_TOKENS",
    "default_tokenize",
    "levenshtein_distance",
    "levenshtein_similarity",
]
