"""Centralized settings for vector-core using pydantic-settings."""

import logging
import math
import os
import threading
import warnings
from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self, cast

from pydantic import (
    Field,
    ModelWrapValidatorHandler,
    PrivateAttr,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from vector_core.config import (
    finite_number,
    load_embedding_config,
    normalize_modalities,
    resolve_profile_name,
    selected_profile_kwargs,
)

logger = logging.getLogger(__name__)

# Carries the loaded profile's name from the source to the model's private state.
_ACTIVE_PROFILE_KEY = "_active_embedding_profile"


class _EmbeddingProfileSource(PydanticBaseSettingsSource):
    """Settings from the embedding profile selected in the shared config file."""

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False  # Unused: __call__ produces every value at once.

    def __call__(self) -> dict[str, Any]:
        config = load_embedding_config()
        if config is None:
            return {}
        # current_state holds the values of every higher-priority source.
        explicit_name = self.current_state.get("embedding_profile_name") or os.environ.get(
            "VECTOR_EMBEDDING_PROFILE_NAME"
        )
        name = resolve_profile_name(
            config,
            service_name=getattr(self.settings_cls, "embedding_service_name", None),
            profile_name=explicit_name,
        )
        if name is None:
            return {}
        values = selected_profile_kwargs(config, name)
        # A different explicit model must not inherit this profile's tokenizer,
        # dimension or input encoding.
        model = self.current_state.get("embedding_model") or os.environ.get(
            "VECTOR_EMBEDDING_MODEL"
        )
        if model and not explicit_name and model != values.get("embedding_model"):
            if model == os.environ.get("VECTOR_EMBEDDING_MODEL"):
                logger.warning(
                    "VECTOR_EMBEDDING_MODEL=%r differs from the model of embedding profile %r, "
                    "so the profile is ignored",
                    model,
                    name,
                )
            return {}
        return {**values, _ACTIVE_PROFILE_KEY: name}


class VectorCoreSettings(BaseSettings):
    """Base settings for vector-core. Extend for domain-specific settings."""

    # The input of a validation error can be every setting, API keys included.
    model_config = SettingsConfigDict(env_prefix="VECTOR_", hide_input_in_errors=True)

    # Key of this server's override in the profile config's [servers] table.
    embedding_service_name: ClassVar[str | None] = None
    _active_embedding_profile: str | None = PrivateAttr(default=None)

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = Field(default=None, repr=False)

    # Collection name override, for servers that share one collection.
    # If set, use this exact name; otherwise generate from path.
    # A server that names its collections itself is unaffected.
    collection_name: str | None = None

    # Embeddings (OpenAI-compatible API)
    embedding_url: str = "http://localhost:8080"
    embedding_model: str = ""
    embedding_dim: int = 0
    embedding_batch_size: int = 8
    embedding_concurrency: int = 2
    embedding_timeout: int = 120
    embedding_document_priority: int | None = None
    # How long a request keeps retrying while the backend is unavailable. Indexing
    # and migrations ride out a restart; a query fails while someone still waits.
    embedding_document_retry_timeout_seconds: float = 600.0
    embedding_query_retry_timeout_seconds: float = 5.0
    # Bounds apply to the complete formatted input, including its role prefix.
    embedding_max_text_chars: int | None = None
    embedding_profile: Literal["auto", "raw", "qwen3", "nemotron3"] = "auto"
    embedding_query_instruction: str = (
        "Given a web search query, retrieve relevant passages that answer the query"
    )
    embedding_query_prefix: str | None = None
    embedding_document_prefix: str | None = None
    # Optional deployment limits reject oversized inputs; they never truncate.
    embedding_max_input_bytes: int | None = None
    embedding_tokenizer_path: Path | None = None
    embedding_input_encoding: Literal["text", "token_ids"] = "text"
    embedding_max_input_tokens: int | None = None
    embedding_tokenizer_add_special_tokens: bool = True
    embedding_reserved_tokens: int = 0
    # Serialized HTTP body budget, independent of per-input model capacity.
    embedding_max_request_bytes: int | None = None
    # Persistent reuse is opt-in: unset namespace means no cache is opened.
    embedding_cache_namespace: str | None = None
    # Cross-process backend request capacity. 0 disables global coordination.
    # Waiting query requests are served before document requests.
    embedding_global_concurrency: int = 0
    # Select a named profile from the config file, overriding its own selection.
    embedding_profile_name: str | None = None
    embedding_query_suffix: str | None = None
    embedding_document_suffix: str | None = None
    # Sent as the request body's "instruction" for backends that format inputs.
    embedding_query_request_instruction: str | None = None
    embedding_document_request_instruction: str | None = None
    # Sent as the request body's "dimensions" for backends that can shorten vectors.
    embedding_dimensions_param: int | None = None
    embedding_api_key: str | None = Field(default=None, repr=False)
    embedding_auto_migrate: Literal["always", "auto", "never"] = "always"
    embedding_inline_migration_max_points: int = 500
    # Input modalities the model embeds; "image" enables multimodal requests.
    # NoDecode: the environment gives a comma-separated list, not JSON.
    embedding_modalities: Annotated[tuple[str, ...], NoDecode] = ("text",)
    # Image normalization before storage and embedding (see normalize_image).
    embedding_media_max_pixels: int = 1_003_520
    embedding_media_max_dimension: int = 4096
    embedding_media_format: Literal["jpeg", "png"] = "jpeg"
    embedding_media_jpeg_quality: int = 90
    # Request "instruction" for multimodal queries; empty uses the query one.
    embedding_visual_query_instruction: str = ""

    # Cache (reconstructible data)
    cache_dir: Path = Path.home() / ".cache" / "vector-core"
    cache_max_size_gb: float = 10.0
    cache_max_entries: int = 100000

    # Shared data directory (persistent data shared by multiple servers)
    # Used for: glossary.db, facts.db
    shared_data_dir: Path = Path.home() / ".local" / "share" / "vector-core"

    # Indexing
    max_file_size_kb: int = 500
    # Legacy compatibility setting; full-source indexers do not cap retained content.
    max_payload_content_chars: int = 30000

    # Search - Hybrid RRF weights
    dense_weight: float = 1.0
    sparse_weight: float = 0.8
    rrf_k: int = 60
    rrf_prefetch_limit: int = 50

    # Search - BM25 weights of sparse document vectors: k1 is how slowly repeated
    # terms saturate, b how strongly long documents are discounted (0 = not at all)
    bm25_k1: float = 1.2
    bm25_b: float = 0.75

    # Timeouts (seconds)
    # search_timeout and qdrant_operation_timeout nest: the latter is the
    # transport bound every Qdrant request is subject to, while the former is
    # an asyncio budget for a whole search and must stay under it to be the
    # binding limit.
    search_timeout: int = 30  # Hybrid search operations
    qdrant_operation_timeout: int = 60  # Transport timeout for any Qdrant request
    file_lock_timeout: float = 10.0  # File locking timeout

    # Limits
    scroll_max_results: int = 100000  # Max points returned by scroll_points

    # GlobalVocabulary settings
    # Cache TTL in seconds - lower values improve multi-server consistency
    # Default 5s is good for multi-server scenarios, increase if running single server
    global_vocab_cache_ttl: float = 5.0

    # Content hash display length (for cache keys, logs, UI)
    # Truncation from SHA256 (64 chars) to this length for display
    content_hash_display_length: int = 16

    # Circuit breaker settings for embedding client
    # Opens after this many consecutive failures
    circuit_breaker_threshold: int = 5
    # Keeps circuit open for this many seconds before allowing retry
    circuit_breaker_reset_seconds: float = 60.0

    @property
    def active_embedding_profile(self) -> str | None:
        """Name of the profile loaded from the config file, if any."""
        return self._active_embedding_profile

    @classmethod
    def for_service(
        cls, service_name: str | None = None, *, profile_name: str | None = None
    ) -> "VectorCoreSettings":
        """Build settings with a server's profile override and an optional explicit profile.

        An explicit profile's values outrank environment variables.
        """
        scoped = cls
        if service_name is not None:
            scoped = type(
                cls.__name__,
                (cls,),
                {"__module__": cls.__module__, "embedding_service_name": service_name},
            )
        return scoped() if profile_name is None else scoped(embedding_profile_name=profile_name)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        profile = _EmbeddingProfileSource(settings_cls)
        # A profile chosen in code outranks the ambient environment.
        if init_settings().get("embedding_profile_name"):
            return init_settings, profile, env_settings, dotenv_settings, file_secret_settings
        return init_settings, env_settings, dotenv_settings, profile, file_secret_settings

    # --- Validators ---

    @model_validator(mode="wrap")
    @classmethod
    def record_active_profile(cls, data: Any, handler: ModelWrapValidatorHandler[Self]) -> Self:
        name = None
        if isinstance(data, Mapping) and _ACTIVE_PROFILE_KEY in data:
            data = dict(data)
            name = data.pop(_ACTIVE_PROFILE_KEY)
        instance = handler(data)
        if name is not None:
            instance._active_embedding_profile = name
        return instance

    @field_validator("embedding_modalities", mode="before")
    @classmethod
    def validate_modalities(cls, v: Any) -> tuple[str, ...]:
        return normalize_modalities(v)

    @field_validator("embedding_media_jpeg_quality", mode="after")
    @classmethod
    def validate_jpeg_quality(cls, v: int) -> int:
        if not 1 <= v <= 100:
            raise ValueError(f"embedding_media_jpeg_quality must be 1..100, got {v}")
        return v

    @field_validator(
        "embedding_max_input_bytes",
        "embedding_max_input_tokens",
        "embedding_max_text_chars",
        "embedding_max_request_bytes",
        "embedding_dimensions_param",
    )
    @classmethod
    def validate_optional_input_limit(cls, v: int | None, info: ValidationInfo) -> int | None:
        if v is not None and (v < 0 or (info.field_name != "embedding_max_input_bytes" and v == 0)):
            raise ValueError(f"{info.field_name} must be positive (bytes also permits 0)")
        return v

    @field_validator(
        "embedding_batch_size",
        "embedding_concurrency",
        "embedding_timeout",
        "max_file_size_kb",
        "max_payload_content_chars",
        "cache_max_entries",
        "rrf_k",
        "rrf_prefetch_limit",
        "search_timeout",
        "qdrant_operation_timeout",
        "scroll_max_results",
        "content_hash_display_length",
        "circuit_breaker_threshold",
        "embedding_media_max_pixels",
        "embedding_media_max_dimension",
        mode="after",
    )
    @classmethod
    def validate_positive_int(cls, v: int, info: ValidationInfo) -> int:
        """Validate that integer settings are positive."""
        if v <= 0:
            raise ValueError(f"{info.field_name} must be positive, got {v}")
        return v

    @field_validator(
        "embedding_global_concurrency",
        "embedding_reserved_tokens",
        "embedding_inline_migration_max_points",
        mode="after",
    )
    @classmethod
    def validate_non_negative_int(cls, v: int) -> int:
        """Validate integer settings where zero explicitly disables a feature."""
        if v < 0:
            raise ValueError(f"Setting must be non-negative, got {v}")
        return v

    @field_validator(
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
        mode="after",
    )
    @classmethod
    def validate_finite_float(cls, v: float, info: ValidationInfo) -> float:
        name = str(info.field_name)
        return finite_number(name, v, maximum=1 if name == "bm25_b" else math.inf)

    @field_validator("embedding_dim", mode="after")
    @classmethod
    def validate_embedding_dim_reasonable(cls, v: int) -> int:
        """Validate embedding dimension. 0 means auto-detect at runtime."""
        if v == 0:
            return v
        if v < 0:
            raise ValueError(f"embedding_dim must be non-negative, got {v}")
        # Common embedding dimensions from popular models
        common_dims = {64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192}
        if v not in common_dims:
            warnings.warn(
                f"embedding_dim={v} is not a common value. "
                f"Common values: {sorted(common_dims)}. "
                f"Ensure this matches your embedding model's output dimension.",
                UserWarning,
                stacklevel=2,
            )
        return v

    @model_validator(mode="after")
    def validate_weights_not_both_zero(self) -> Self:
        """Ensure at least one search weight is positive."""
        if self.dense_weight == 0 and self.sparse_weight == 0:
            raise ValueError("At least one of dense_weight or sparse_weight must be > 0")
        return self


class _ProfileSettings(VectorCoreSettings):
    """Validate a proposed profile without inheriting a broken active one or environment."""

    model_config = SettingsConfigDict(defer_build=True)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)


_defaults: list[VectorCoreSettings] = []
_defaults_lock = threading.Lock()


def _default_settings() -> VectorCoreSettings:
    """The default settings, built once, as threads that built their own would lose changes."""
    if not _defaults:
        with _defaults_lock:
            if not _defaults:
                _defaults.append(VectorCoreSettings())
    return _defaults[0]


class _DefaultSettings:
    """Stands in for the default settings, which are built on first use, not on import.

    So a wrong environment breaks neither an import nor ``--help``, and a command
    can report what is wrong with it. ``isinstance()`` and tools that patch
    attributes, which look at ``__class__`` and ``__dict__``, see the settings.
    Special methods that Python looks up on the class are forwarded one by one.
    """

    __slots__ = ()

    def __getattribute__(self, name: str) -> Any:
        return getattr(_default_settings(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(_default_settings(), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(_default_settings(), name)

    def __copy__(self) -> VectorCoreSettings:
        return _default_settings().model_copy()

    def __iter__(self) -> Iterator[tuple[str, Any]]:
        return iter(_default_settings())

    def __repr__(self) -> str:
        return repr(_default_settings())

    def __str__(self) -> str:
        return str(_default_settings())


# Default settings instance (can be overridden)
settings = cast(VectorCoreSettings, _DefaultSettings())


@cache
def _service_settings(service_name: str) -> VectorCoreSettings:
    return VectorCoreSettings.for_service(service_name)


def clear_service_settings_cache() -> None:
    """Make service-scoped settings reread the environment and profile file."""
    _service_settings.cache_clear()


class VectorCoreSettingsMixin:
    """
    Mixin providing automatic delegation to VectorCoreSettings.

    Use this mixin in server-specific settings classes to inherit common
    vector-core properties without duplicating @property methods.

    Example:
        class MyServerSettings(VectorCoreSettingsMixin, BaseSettings):
            model_config = SettingsConfigDict(env_prefix="MYSERVER_")

            # Server-specific settings only
            my_setting: str = "default"

            # Access vector-core settings via attribute access:
            # settings.embedding_url -> delegates to vector_core.settings.embedding_url

    The mixin uses __getattr__ for dynamic delegation, which means:
    - Any attribute not found on the class is looked up in vector-core settings
    - Server-specific settings take precedence (defined on the class itself)
    - IDE autocomplete may be limited; use type stubs if needed
    """

    # Set to read vector-core settings with this server's embedding profile override.
    embedding_service_name: ClassVar[str | None] = None

    # Properties to delegate to vector-core settings
    # Subclasses can extend this set if needed
    _delegated_properties: frozenset[str] = frozenset(
        {
            # Qdrant
            "qdrant_url",
            "qdrant_api_key",
            "collection_name",
            # Embeddings
            "embedding_url",
            "embedding_model",
            "embedding_dim",
            "embedding_batch_size",
            "embedding_concurrency",
            "embedding_timeout",
            "embedding_document_priority",
            "embedding_document_retry_timeout_seconds",
            "embedding_query_retry_timeout_seconds",
            "embedding_max_text_chars",
            "embedding_profile",
            "embedding_query_instruction",
            "embedding_query_prefix",
            "embedding_document_prefix",
            "embedding_max_input_bytes",
            "embedding_tokenizer_path",
            "embedding_input_encoding",
            "embedding_max_input_tokens",
            "embedding_tokenizer_add_special_tokens",
            "embedding_reserved_tokens",
            "embedding_max_request_bytes",
            "embedding_cache_namespace",
            "embedding_global_concurrency",
            "embedding_profile_name",
            "embedding_query_suffix",
            "embedding_document_suffix",
            "embedding_query_request_instruction",
            "embedding_document_request_instruction",
            "embedding_dimensions_param",
            "embedding_api_key",
            "embedding_auto_migrate",
            "embedding_inline_migration_max_points",
            "embedding_modalities",
            "embedding_media_max_pixels",
            "embedding_media_max_dimension",
            "embedding_media_format",
            "embedding_media_jpeg_quality",
            "embedding_visual_query_instruction",
            "active_embedding_profile",
            # Cache
            "cache_dir",
            "cache_max_size_gb",
            "cache_max_entries",
            # Shared data
            "shared_data_dir",
            # Indexing
            "max_file_size_kb",
            "max_payload_content_chars",
            # Search
            "dense_weight",
            "sparse_weight",
            "rrf_k",
            "rrf_prefetch_limit",
            "bm25_k1",
            "bm25_b",
            # Timeouts
            "search_timeout",
            "qdrant_operation_timeout",
            "file_lock_timeout",
            # Limits
            "scroll_max_results",
            # GlobalVocabulary
            "global_vocab_cache_ttl",
            # Display
            "content_hash_display_length",
            # Circuit breaker
            "circuit_breaker_threshold",
            "circuit_breaker_reset_seconds",
        }
    )

    def __getattr__(self, name: str) -> Any:
        """Delegate attribute access to vector-core settings for known properties."""
        if name in self._delegated_properties:
            service = self.embedding_service_name
            return getattr(settings if service is None else _service_settings(service), name)
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")
