"""Embedding client for OpenAI-compatible APIs (llama.cpp, vLLM, etc.)."""

import asyncio
import base64
import hashlib
import json
import logging
import math
import re
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cached_property
from importlib.util import find_spec
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, NoReturn, TypeVar
from urllib.parse import unquote, urlsplit

import httpx

from vector_core.config import finite_number, normalize_modalities
from vector_core.embeddings.cache import EmbeddingCache
from vector_core.embeddings.identity import EmbeddingIdentity
from vector_core.embeddings.limiter import GlobalRequestLimiter
from vector_core.embeddings.media import (
    ImagePart,
    MediaStore,
    MultimodalInput,
    TextPart,
    accepts_multimodal,
)
from vector_core.errors import (
    CircuitBreakerOpenError,
    EmbeddingServiceError,
    EmbeddingUnavailableError,
    public_url,
    redact_url,
)
from vector_core.settings import VectorCoreSettings, VectorCoreSettingsMixin, settings
from vector_core.utils.async_helpers import _gather_requests

__all__ = [
    "CircuitBreakerOpenError",
    "EmbeddingClient",
    "EmbeddingInputRejectedError",
    "EmbeddingInputTooLongError",
    "EmbeddingModalityError",
    "EmbeddingRequestTooLargeError",
    "EmbeddingRole",
    "EmbeddingServiceError",
    "EmbeddingSpan",
    "EmbeddingUnavailableError",
    "SyncEmbeddingClient",
]

logger = logging.getLogger(__name__)
EmbeddingRole = Literal["query", "document"]
T = TypeVar("T")

# Seconds between the attempts of a request, doubling up to the maximum.
_INITIAL_RETRY_DELAY = 1.0
_MAX_RETRY_DELAY = 30.0
# Even a busy backend accepts connections at once; an unreachable host does not.
_CONNECT_TIMEOUT = 5.0

# Priority of the embedding requests made in this context: True serves them
# before document requests at the cross-process limiter. embed_batch() and
# embed_all(), which every public embedding call goes through, set it from their
# own role for their duration, so a call never inherits it from the context it
# was started in. A context variable keeps _embed_prepared_batch(texts)
# unchanged for callers and test doubles, and reaches the batch tasks that
# embed_all() starts.
_query_priority: ContextVar[bool] = ContextVar(
    "vector_core_embedding_query_priority", default=False
)
# Role of the current embedding call, for per-role request fields. Set with the
# priority above, and a context variable for the same reason.
_request_role: ContextVar[EmbeddingRole] = ContextVar(
    "vector_core_embedding_request_role", default="document"
)
# Set only by resolve_identity() around its probe: the next embed_batch() or
# embed_all() runs at query priority whatever its role, and clears the grant
# for everything it calls or starts.
_identity_probe: ContextVar[bool] = ContextVar(
    "vector_core_embedding_identity_probe", default=False
)
# A per-call request "instruction" replacing the role's configured one.
_instruction_override: ContextVar[str | None] = ContextVar(
    "vector_core_embedding_instruction_override", default=None
)
# A per-call retry budget replacing the role's. Set with the priority above.
_retry_timeout_override: ContextVar[float | None] = ContextVar(
    "vector_core_embedding_retry_timeout_override", default=None
)
# Chat-template control tokens that user text must not inject into multimodal requests.
_CONTROL_TOKENS = re.compile(
    r"<\|(?:im_start|im_end|endoftext|vision_start|vision_end|image_pad|video_pad)\|>"
)
# Prefix of persistent cache payloads for multimodal inputs; text payloads are unchanged.
_PARTS_CACHE_PREFIX = "\0vc-parts-v1\0"
# How many bytes a step of a tokenizer makes of one at most, counting the marks
# that some put before each word. Steps that are not listed may have no limit.
_BYTE_GROWTH = {
    **dict.fromkeys(("Sequence", "Strip", "StripAccents"), 1.0),
    **{"Lowercase": 1.5, "NFC": 3, "NFD": 3, "BertNormalizer": 3, "NFKC": 11, "NFKD": 11},
    **dict.fromkeys(("Split", "Whitespace", "WhitespaceSplit", "Punctuation", "Digits"), 1.0),
    **{"BertPreTokenizer": 1.0, "ByteLevel": 4, "Metaspace": 5},
}
# What all steps together may reach for a short text not to be tokenized
_MAX_BYTE_GROWTH = 16
# The post-processors that add tokens
_TEMPLATES = frozenset({"TemplateProcessing", "BertProcessing", "RobertaProcessing"})


def _check_retry_timeout(value: float | None) -> None:
    if value is not None:
        finite_number("retry_timeout", value)


@contextmanager
def _embedding_call(role: EmbeddingRole, retry_timeout: float | None) -> Iterator[None]:
    """Run one embedding call in its own role and retry budget.

    Its priority is that of the role, or of the identity probe.
    """
    _check_retry_timeout(retry_timeout)
    priority = _query_priority.set(role == "query" or _identity_probe.get())
    probe = _identity_probe.set(False)
    request_role = _request_role.set(role)
    override = _retry_timeout_override.set(retry_timeout)
    try:
        yield
    finally:
        _retry_timeout_override.reset(override)
        _request_role.reset(request_role)
        _identity_probe.reset(probe)
        _query_priority.reset(priority)


def given(**options: Any) -> dict[str, Any]:
    """The options that are set, as an override of a method may not know the others."""
    return {name: value for name, value in options.items() if value is not None}


def _without_priority(
    callback: Callable[[int, int], None] | None,
) -> Callable[[int, int], None] | None:
    """Run a caller's progress callback, and any task it starts, outside query priority."""
    if callback is None:
        return None

    def call(completed: int, total: int) -> None:
        token = _query_priority.set(False)
        try:
            callback(completed, total)
        finally:
            _query_priority.reset(token)

    return call


@dataclass(frozen=True)
class EmbeddingSpan:
    """One exact half-open character range in an unmodified source string."""

    start: int
    end: int
    text: str


class EmbeddingInputTooLongError(ValueError):
    """A complete formatted input exceeds an explicitly configured limit."""

    def __init__(self, index: int, role: EmbeddingRole, measured: int, limit: int, unit: str):
        self.index = index
        self.role = role
        self.measured = measured
        self.limit = limit
        self.unit = unit
        super().__init__(
            f"Embedding {role} input {index} needs {measured} {unit}; limit is {limit}. "
            "Split the complete document into searchable spans or shorten the query explicitly."
        )


class EmbeddingRequestTooLargeError(ValueError):
    """One complete input cannot fit the configured HTTP request body budget."""


class EmbeddingInputRejectedError(ValueError):
    """The backend rejected complete input; this is not a service outage."""

    def __init__(self, status_code: int, reason: str):
        self.status_code = status_code
        self.reason = reason
        super().__init__(f"Embedding backend rejected input ({status_code}): {reason}")


class EmbeddingModalityError(EmbeddingServiceError):
    """The configured model or input encoding cannot embed an input's modality."""


_REQUEST_ERRORS = (
    EmbeddingServiceError,
    EmbeddingInputRejectedError,
    EmbeddingRequestTooLargeError,
)


def _copy_request_error(error: Exception) -> Exception:
    """Keep the request failure and its cause, but not another caller's traceback."""
    # The message in .args is not enough to call every request error's constructor.
    copy = Exception.__new__(type(error), *error.args)
    copy.__dict__.update(error.__dict__)
    if hasattr(error, "__notes__"):
        copy.__notes__ = error.__notes__.copy()
    copy.__cause__ = error.__cause__
    copy.__context__ = error.__context__
    copy.__suppress_context__ = error.__suppress_context__
    return copy


async def _gather_or_cancel(coros: Iterable[Coroutine[Any, Any, T]]) -> list[T]:
    """gather(), but a failure or cancellation also stops the requests still under way.

    If the service proves to be unavailable, that is the failure to raise,
    whichever request failed first.
    """
    tasks = [asyncio.create_task(coro) for coro in coros]
    try:
        return await _gather_requests(*tasks)
    except (EmbeddingServiceError, ValueError):
        failures = (task.exception() for task in tasks if not task.cancelled())
        outage = next((e for e in failures if isinstance(e, CircuitBreakerOpenError)), None)
        if outage is None:
            raise
    raise outage


def _sanitize_text(text: str) -> str:
    """Remove control tokens, including any that a removal itself would form."""
    while (cleaned := _CONTROL_TOKENS.sub("", text)) != text:
        text = cleaned
    return text


def _url_secrets(url: str) -> list[str]:
    try:
        parts = urlsplit(url)
    except ValueError:  # The first request reports it.
        return []
    password = parts.password or ""
    return [password, unquote(password), parts.query]


def _retry_after_seconds(response: httpx.Response) -> float:
    """Parse a numeric Retry-After header, bounded to one minute."""
    try:
        seconds = float(response.headers.get("Retry-After", ""))
    except ValueError:
        return 0.0
    return min(max(seconds, 0.0), 60.0) if math.isfinite(seconds) else 0.0


def _step_types(step: Any) -> list[str]:
    """The types of a tokenizer's component and of those within it."""
    return [] if step is None else re.findall(r'"type":"(\w+)"', step.__getstate__().decode())


def _special_token_count(tokenizer: Any) -> int | None:
    """How many tokens a tokenizer adds to every text, or None if the others may be too many.

    There may be _MAX_BYTE_GROWTH of them for each byte of the text. Some
    tokenizers replace a character by any amount of text, or repeat the input.
    """
    steps = _step_types(tokenizer.normalizer) + _step_types(tokenizer.pre_tokenizer)
    growth = math.prod(_BYTE_GROWTH.get(step, math.inf) for step in steps)
    # Of the post-processors, these two add no tokens.
    adding = [
        step
        for step in _step_types(tokenizer.post_processor)
        if step not in {"Sequence", "ByteLevel"}
    ]
    model = tokenizer.model
    # Such a model makes a token of each byte of a character it does not know, affixes included.
    affixes = getattr(model, "byte_fallback", False) and (
        getattr(model, "continuing_subword_prefix", None)
        or getattr(model, "end_of_word_suffix", None)
    )
    if growth > _MAX_BYTE_GROWTH or affixes:
        return None
    # What one template makes of the output of another is hard to tell.
    if len(adding) > 1 or not _TEMPLATES.issuperset(adding):
        return None
    try:
        plain = tokenizer.encode("a", add_special_tokens=False)
    except Exception:  # The vocabulary may have neither this letter nor a token for unknown text.
        return None
    if not plain.ids or len(tokenizer.post_process(plain, None, False).ids) != len(plain.ids):
        return None
    return len(tokenizer.encode("").ids)


class _TransientGatewayError(httpx.HTTPStatusError):
    """A retryable gateway response retaining its HTTP request and response."""


class EmbeddingClient:
    """
    Generate dense embeddings via OpenAI-compatible /v1/embeddings endpoint.

    Works with:
    - llama.cpp server
    - vLLM
    - OpenAI API
    - Any OpenAI-compatible embedding API
    """

    def __init__(  # noqa: PLR0912, PLR0915, PLR0917
        self,
        base_url: str | None = None,
        model: str | None = None,
        batch_size: int | None = None,
        timeout: float | None = None,
        concurrency: int | None = None,
        dim: int | None = None,
        cache_namespace: str | None = None,
        cache_path: Path | None = None,
        global_concurrency: int | None = None,
        limiter_dir: Path | None = None,
        *,
        profile: str | None = None,
        query_instruction: str | None = None,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        max_input_bytes: int | None = None,
        tokenizer_path: Path | None = None,
        max_input_tokens: int | None = None,
        max_text_chars: int | None = None,
        tokenizer_add_special_tokens: bool | None = None,
        reserved_tokens: int | None = None,
        max_request_bytes: int | None = None,
        input_encoding: Literal["text", "token_ids"] | None = None,
        query_suffix: str | None = None,
        document_suffix: str | None = None,
        query_request_instruction: str | None = None,
        document_request_instruction: str | None = None,
        dimensions_param: int | None = None,
        api_key: str | None = None,
        auto_migrate: Literal["always", "auto", "never"] | None = None,
        inline_migration_max_points: int | None = None,
        supported_modalities: Sequence[str] | None = None,
        media_preprocessing: dict[str, Any] | None = None,
        visual_query_instruction: str | None = None,
        media_store: MediaStore | None = None,
        document_retry_timeout: float | None = None,
        query_retry_timeout: float | None = None,
        config: VectorCoreSettings | VectorCoreSettingsMixin | None = None,
    ):
        """
        Initialize embedding client.

        Args:
            base_url: Base URL of embedding API. Default from settings.
            model: Model name. Default from settings.
            batch_size: Max texts per batch. Default from settings.
            timeout: Request timeout in seconds. Default from settings.
            concurrency: Max concurrent batch requests. Default from settings.
            dim: Embedding dimension. Default from settings.
            cache_namespace: Stable model/deployment identity enabling persistent reuse.
            cache_path: Persistent cache database path. Default under cache_dir.
            global_concurrency: Cross-process HTTP request capacity. 0 disables it.
                Waiting query requests are served before document requests.
            limiter_dir: Directory containing stable request-slot lock files.
            query_request_instruction: Body "instruction" of query requests.
            document_request_instruction: Body "instruction" of document requests.
            dimensions_param: Body "dimensions" of every request.
            api_key: Bearer token. Takes precedence over credentials in base_url.
            auto_migrate: Migration policy of indexes this client binds. Default from
                config, else the global settings when binding.
            inline_migration_max_points: Largest index the "auto" policy migrates.
                Same default.
            supported_modalities: Input modalities of the model, always including "text".
            media_preprocessing: Image normalization identity (``normalize_image``
                keyword arguments). Default from settings when images are supported.
            visual_query_instruction: Body "instruction" of multimodal queries.
                Empty falls back to query_request_instruction.
            media_store: Store resolving image parts. Default under shared_data_dir.
            document_retry_timeout: Seconds a document request keeps retrying while
                the backend is unavailable. 0 disables retries. Default from settings.
                Every embedding method takes a ``retry_timeout`` for one call.
            query_retry_timeout: The same for query requests. Default from settings.
            config: Settings supplying every default. Default is the global settings.
        """
        cfg: Any = settings if config is None else config
        if config is not None:
            if auto_migrate is None:
                auto_migrate = cfg.embedding_auto_migrate
            if inline_migration_max_points is None:
                inline_migration_max_points = cfg.embedding_inline_migration_max_points
        self.auto_migrate = auto_migrate
        self.inline_migration_max_points = inline_migration_max_points
        # Accept the OpenAI convention of a base URL ending in /v1.
        self.base_url = re.sub(
            r"(?<=[^/])/v1$", "", (base_url or cfg.embedding_url).rstrip("/")
        ).rstrip("/")
        self.model = model or cfg.embedding_model
        self.batch_size = batch_size or cfg.embedding_batch_size
        self.timeout = float(timeout or cfg.embedding_timeout)
        self.concurrency = concurrency or cfg.embedding_concurrency
        self.document_priority = cfg.embedding_document_priority
        self.document_retry_timeout = finite_number(
            "document_retry_timeout",
            document_retry_timeout
            if document_retry_timeout is not None
            else cfg.embedding_document_retry_timeout_seconds,
        )
        self.query_retry_timeout = finite_number(
            "query_retry_timeout",
            query_retry_timeout
            if query_retry_timeout is not None
            else cfg.embedding_query_retry_timeout_seconds,
        )
        self.dim = dim if dim is not None else cfg.embedding_dim
        self._max_text_chars = (
            max_text_chars if max_text_chars is not None else cfg.embedding_max_text_chars
        )
        self.profile = profile if profile is not None else cfg.embedding_profile
        if self.profile == "auto":
            alias = self.model.lower().replace("_", "-")
            self.profile = (
                "nemotron3"
                if "nemotron-3-embed" in alias
                else "qwen3"
                if "qwen3-embedding" in alias
                else "raw"
            )
        if self.profile not in {"raw", "qwen3", "nemotron3"}:
            raise ValueError(f"Unknown embedding profile: {self.profile}")
        instruction = (
            query_instruction if query_instruction is not None else cfg.embedding_query_instruction
        )
        default_query = {
            "raw": "",
            "qwen3": f"Instruct: {instruction}\nQuery:",
            "nemotron3": "query: ",
        }
        query_prefix = query_prefix if query_prefix is not None else cfg.embedding_query_prefix
        document_prefix = (
            document_prefix if document_prefix is not None else cfg.embedding_document_prefix
        )
        self.query_prefix = default_query[self.profile] if query_prefix is None else query_prefix
        self.document_prefix = (
            ("passage: " if self.profile == "nemotron3" else "")
            if document_prefix is None
            else document_prefix
        )
        suffix = query_suffix if query_suffix is not None else cfg.embedding_query_suffix
        self.query_suffix = suffix or ""
        suffix = document_suffix if document_suffix is not None else cfg.embedding_document_suffix
        self.document_suffix = suffix or ""
        self.query_request_instruction = (
            query_request_instruction
            if query_request_instruction is not None
            else cfg.embedding_query_request_instruction
        )
        self.document_request_instruction = (
            document_request_instruction
            if document_request_instruction is not None
            else cfg.embedding_document_request_instruction
        )
        self.dimensions_param = (
            dimensions_param if dimensions_param is not None else cfg.embedding_dimensions_param
        )
        if self.dimensions_param is not None and self.dimensions_param <= 0:
            raise ValueError("Embedding dimensions parameter must be positive")
        self.supported_modalities = normalize_modalities(
            supported_modalities if supported_modalities is not None else cfg.embedding_modalities
        )
        if media_preprocessing is None and "image" in self.supported_modalities:
            media_preprocessing = {
                "max_pixels": cfg.embedding_media_max_pixels,
                "max_dimension": cfg.embedding_media_max_dimension,
                "fmt": cfg.embedding_media_format,
            }
            if cfg.embedding_media_format == "jpeg":
                media_preprocessing["jpeg_quality"] = cfg.embedding_media_jpeg_quality
        self.media_preprocessing = media_preprocessing
        self.visual_query_instruction = (
            visual_query_instruction
            if visual_query_instruction is not None
            else cfg.embedding_visual_query_instruction
        )
        self.media_store = media_store or MediaStore(cfg.shared_data_dir / "media")
        self._api_key = (api_key if api_key is not None else cfg.embedding_api_key) or None
        self._shown_url = public_url(self.base_url)
        secrets = {secret for secret in (self._api_key, *_url_secrets(self.base_url)) if secret}
        # The longest come first, and a short one is not looked for within other words.
        self._secrets = [
            rf"(?<!\w){re.escape(secret)}(?!\w)"
            for secret in sorted(secrets, key=len, reverse=True)
        ]
        self.max_input_tokens = (
            max_input_tokens if max_input_tokens is not None else cfg.embedding_max_input_tokens
        )
        self.tokenizer_add_special_tokens = (
            tokenizer_add_special_tokens
            if tokenizer_add_special_tokens is not None
            else cfg.embedding_tokenizer_add_special_tokens
        )
        self.reserved_tokens = (
            reserved_tokens if reserved_tokens is not None else cfg.embedding_reserved_tokens
        )
        self.max_request_bytes = (
            max_request_bytes if max_request_bytes is not None else cfg.embedding_max_request_bytes
        )
        self.input_encoding = (
            input_encoding if input_encoding is not None else cfg.embedding_input_encoding
        )
        if self.input_encoding not in {"text", "token_ids"}:
            raise ValueError(f"Unknown embedding input encoding: {self.input_encoding}")
        tokenizer_path = tokenizer_path or cfg.embedding_tokenizer_path
        self._tokenizer_json: bytes | None = None
        self.tokenizer_fingerprint = None
        self.tokenizer_implementation = None
        self.tokenizer_version = None
        if tokenizer_path is not None:
            if find_spec("tokenizers") is None:
                raise ValueError("Local embedding tokenizer requires vector-core[tokenizer]")
            self._tokenizer_json = Path(tokenizer_path).read_bytes()
            self.tokenizer_fingerprint = hashlib.sha256(self._tokenizer_json).hexdigest()
            if self.input_encoding == "token_ids":
                import tokenizers  # noqa: PLC0415 - optional dependency

                if getattr(self._tokenizer.model, "dropout", None) not in (None, 0.0):
                    raise ValueError("Token-ID embedding input requires a deterministic tokenizer")
                self.tokenizer_implementation = "tokenizers"
                self.tokenizer_version = tokenizers.__version__
        if self.input_encoding == "token_ids" and self._tokenizer_json is None:
            raise ValueError("Token-ID embedding input requires a local tokenizer")
        byte_limit = (
            max_input_bytes if max_input_bytes is not None else cfg.embedding_max_input_bytes
        )
        self.max_input_bytes = byte_limit or 0
        if self.max_input_bytes < 0 or (
            self.max_input_tokens is not None and self.max_input_tokens <= 0
        ):
            raise ValueError("Embedding input limits must be positive (bytes also permits 0)")
        if self._tokenizer_json is None and self.max_input_tokens is not None:
            raise ValueError("An embedding token limit requires a local tokenizer")
        if self._max_text_chars is not None and self._max_text_chars <= 0:
            raise ValueError("Embedding character limit must be positive")
        if self.reserved_tokens < 0:
            raise ValueError("Embedding reserved token count must be non-negative")
        if self.max_input_tokens is not None and self.reserved_tokens >= self.max_input_tokens:
            raise ValueError("Embedding token limit leaves no room for input")
        if self.max_request_bytes is not None and self.max_request_bytes <= 0:
            raise ValueError("Embedding request byte limit must be positive")
        self._identity: EmbeddingIdentity | None = None
        self._identity_probed = False
        self._identity_lock = asyncio.Lock()
        self.cache_namespace = (
            cache_namespace if cache_namespace is not None else cfg.embedding_cache_namespace
        )
        self._cache_path = cache_path or (cfg.cache_dir / "embeddings.db")
        self._cache_max_entries: int = cfg.cache_max_entries
        self._embedding_cache: EmbeddingCache | None = None
        self._embedding_cache_init_lock = asyncio.Lock()
        self._persistent_cache_failed = False
        capacity = (
            global_concurrency
            if global_concurrency is not None
            else cfg.embedding_global_concurrency
        )
        limiter_scope = "\0".join((self.base_url, self.model))
        self._request_limiter = GlobalRequestLimiter(
            capacity,
            limiter_scope,
            limiter_dir or (cfg.cache_dir / "embedding-request-locks"),
        )

        # Persistent HTTP client (reuse connections)
        self._client: httpx.AsyncClient | None = None
        # Track the event loop where client was created (for safe cleanup)
        self._client_loop: asyncio.AbstractEventLoop | None = None
        # Query embedding cache (LRU, in-memory)
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_max_size = 100
        self._query_flights: dict[
            tuple[EmbeddingRole, str | None, str, float],
            asyncio.Future[list[float] | Exception | None],
        ] = {}

        # Circuit breaker state (protects against repeated calls to unavailable service)
        self._circuit_failure_count = 0
        self._circuit_open_until: float | None = None
        self._circuit_threshold = cfg.circuit_breaker_threshold
        self._circuit_reset_time = cfg.circuit_breaker_reset_seconds
        self._circuit_lock = threading.Lock()  # Thread-safe circuit state access

    @cached_property
    def _tokenizer(self) -> Any:
        """The local tokenizer, parsed on first use, as a large one takes half a second."""
        if self._tokenizer_json is None:
            return None
        from tokenizers import Tokenizer  # noqa: PLC0415 - optional dependency

        try:
            tokenizer = Tokenizer.from_str(self._tokenizer_json.decode("utf-8"))
        except Exception as error:  # The library has no exception type of its own.
            raise ValueError(f"The embedding tokenizer file is unusable: {error}") from error
        tokenizer.no_truncation()
        tokenizer.no_padding()
        return tokenizer

    @cached_property
    def _special_tokens(self) -> int | None:
        """What _special_token_count() finds, remembered in a file next to the persistent cache.

        A new process then handles short texts without parsing the tokenizer. The
        file is only ever created, as nothing that has its name may be replaced.
        """
        directory = self._cache_path.with_name("tokenizer-overhead")
        memory = directory / f"{self.tokenizer_fingerprint}.json"
        if self.cache_namespace:
            with suppress(OSError, ValueError, KeyError, TypeError):
                known = json.loads(memory.read_text())["special_tokens"]
                if type(known) is int and known >= 0:
                    return known
        count = _special_token_count(self._tokenizer)
        if self.cache_namespace and count is not None:
            with suppress(OSError):
                directory.mkdir(parents=True, exist_ok=True)
                with memory.open("x") as file:
                    file.write(json.dumps({"special_tokens": count}))
        return count

    @classmethod
    def from_settings(
        cls, cfg: VectorCoreSettings | VectorCoreSettingsMixin, **overrides: Any
    ) -> "EmbeddingClient":
        """Build a client from ``cfg`` alone; constructor arguments in ``overrides`` win."""
        return cls(**{"config": cfg, **overrides})

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create persistent HTTP client."""
        if self._client is None:
            # A no-op auth stops httpx replacing the bearer token with URL credentials.
            auth: dict[str, Any] = (
                {"headers": {"Authorization": f"Bearer {self._api_key}"}, "auth": httpx.Auth()}
                if self._api_key
                else {}
            )
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=min(self.timeout, _CONNECT_TIMEOUT)),
                limits=httpx.Limits(max_keepalive_connections=5, max_connections=10),
                **auth,
            )
            # Track the loop where client was created for safe cleanup
            self._client_loop = asyncio.get_running_loop()
        return self._client

    async def close(self) -> None:
        """
        Close the HTTP client and reset circuit breaker. Call on shutdown.

        SAFETY: If called from a different event loop than where the client was
        created (e.g., during atexit cleanup via asyncio.run()), we skip the
        async close to avoid "Event loop is closed" errors. The client will be
        GC'd and connections will timeout naturally.
        """
        try:
            if self._client:
                try:
                    current_loop = asyncio.get_running_loop()
                    if self._client_loop is current_loop:
                        # Same loop - safe to close properly
                        await self._client.aclose()
                    else:
                        # Different loop - cannot safely close httpx client
                        # httpx.AsyncClient has internal locks bound to creation loop
                        logger.debug(
                            "Skipping async httpx client close (called from different event loop)"
                        )
                except RuntimeError:
                    # No running loop - cannot close async resources
                    logger.debug("Skipping async httpx client close (no running event loop)")
        finally:
            self._client = None
            self._client_loop = None
            cache = self._embedding_cache
            self._embedding_cache = None
            if cache is not None:
                try:
                    cache.close()
                except Exception:
                    logger.warning("Could not close persistent embedding cache", exc_info=True)
            # Reset circuit breaker state even when HTTP shutdown is cancelled.
            with self._circuit_lock:
                self._circuit_failure_count = 0
                self._circuit_open_until = None

    async def __aenter__(self) -> "EmbeddingClient":
        """Context manager entry."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Context manager exit - ensures client is closed."""
        await self.close()

    def _check_circuit(self) -> None:
        """
        Check circuit breaker state. Raises CircuitBreakerOpenError if open.

        When the circuit is open, this fast-fails requests instead of waiting
        for the service that we know is down. After the reset time passes,
        the circuit enters "half-open" state and allows one request through.
        """
        with self._circuit_lock:
            if self._circuit_open_until is None:
                return  # Circuit is closed, allow request

            now = time.monotonic()
            if now < self._circuit_open_until:
                # Circuit is still open
                retry_after = self._circuit_open_until - now
                raise CircuitBreakerOpenError(self._shown_url, retry_after)

            # Circuit timeout expired - enter half-open state
            # Allow request through, will reset or re-open based on result
            logger.info(f"Circuit breaker half-open: allowing request to {self._shown_url}")

    def _record_success(self) -> None:
        """Record a successful request. Resets failure count and closes circuit."""
        with self._circuit_lock:
            if self._circuit_failure_count > 0 or self._circuit_open_until is not None:
                logger.info(f"Circuit breaker closed: {self._shown_url} is healthy")
            self._circuit_failure_count = 0
            self._circuit_open_until = None

    def _record_failure(self) -> bool:
        """
        Record a failed request. May open the circuit if threshold is reached.

        Called after all retries are exhausted for a single request.

        Returns:
            Whether the circuit is open now
        """
        with self._circuit_lock:
            self._circuit_failure_count += 1
            if self._circuit_failure_count >= self._circuit_threshold:
                if self._circuit_open_until is None:
                    self._circuit_open_until = time.monotonic() + self._circuit_reset_time
                    logger.warning(
                        f"Circuit breaker opened: {self._shown_url} failed "
                        f"{self._circuit_failure_count} times. "
                        f"Blocking requests for {self._circuit_reset_time}s"
                    )
                else:
                    # Already open, extend the timeout
                    self._circuit_open_until = time.monotonic() + self._circuit_reset_time
            return self._circuit_open_until is not None

    async def embed_batch(
        self,
        texts: list[str],
        *,
        role: EmbeddingRole = "document",
        retry_timeout: float | None = None,
    ) -> list[list[float]]:
        """
        Embed a batch of texts.

        Args:
            texts: List of texts to embed
            role: ``"query"`` requests are served before document requests at
                the cross-process global concurrency limit.
            retry_timeout: Seconds to keep retrying, replacing the role's budget,
                for example while someone waits for a single document.

        Returns:
            List of embedding vectors in same order as input

        Raises:
            CircuitBreakerOpenError: If service is known to be unavailable, or, as
                EmbeddingUnavailableError, if it stays so for the whole retry budget
            EmbeddingServiceError: If embedding fails otherwise
        """
        self._check_identity()
        prepared = self._prepare_texts(texts, role=role)
        results = []
        with _embedding_call(role, retry_timeout):
            for _, batch in self._request_batches(prepared, role=role):
                results.extend(await self._embed_prepared_batch(batch))
        return results

    def _request_instruction(self, role: EmbeddingRole) -> str | None:
        override = _instruction_override.get()
        if override is not None:
            return override
        return (
            self.query_request_instruction if role == "query" else self.document_request_instruction
        )

    def _request_payload(
        self, inputs: Sequence[str | list[int]], *, role: EmbeddingRole
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"input": inputs, "model": self.model, "encoding_format": "float"}
        instruction = self._request_instruction(role)
        if instruction is not None:
            payload["instruction"] = instruction
        if self.dimensions_param is not None:
            payload["dimensions"] = self.dimensions_param
        if role == "document" and self.document_priority is not None:
            payload["priority"] = self.document_priority
        return payload

    def _request_batches(
        self, texts: list[str], *, role: EmbeddingRole = "document"
    ) -> list[tuple[int, list[str | list[int]]]]:
        """Pack complete inputs using the same JSON serializer as the HTTP transport."""
        batches: list[tuple[int, list[str | list[int]]]] = []
        start = 0
        batch: list[str | list[int]] = []
        # JSON array elements serialize independently. Measure singleton bodies
        # once rather than re-tokenizing every growing batch candidate.
        overhead = (
            len(
                httpx.Request(
                    "POST", self.base_url, json=self._request_payload([], role=role)
                ).content
            )
            if self.max_request_bytes is not None
            else 0
        )
        batch_bytes = overhead
        for index, text in enumerate(texts):
            value: str | list[int] = text
            if self.input_encoding == "token_ids":
                assert self._tokenizer is not None
                value = self._tokenizer.encode(
                    text, add_special_tokens=self.tokenizer_add_special_tokens
                ).ids
                # Validate the exact ID sequence retained for budgeting and HTTP.
                self._validate_formatted(text, index=index, role=role, token_count=len(value))
            if self.max_request_bytes is not None:
                singleton_bytes = len(
                    httpx.Request(
                        "POST", self.base_url, json=self._request_payload([value], role=role)
                    ).content
                )
                if singleton_bytes > self.max_request_bytes:
                    raise EmbeddingRequestTooLargeError(
                        f"Embedding input {index} needs a {singleton_bytes}-byte HTTP body; "
                        f"request limit is {self.max_request_bytes} bytes. "
                        "Increase the transport budget or explicitly split the document."
                    )
                item_bytes = singleton_bytes - overhead
                size = batch_bytes + item_bytes + bool(batch)
                if size > self.max_request_bytes:
                    batches.append((start, batch))
                    start, batch = index, []
                    size = singleton_bytes
                batch_bytes = size
            batch.append(value)
            if len(batch) == self.batch_size:
                batches.append((start, batch))
                start, batch = index + 1, []
                batch_bytes = overhead
        if batch:
            batches.append((start, batch))
        return batches

    def _redact(self, text: str) -> str:
        """Remove credentials from what a backend or an exception says."""
        text = redact_url(text)
        return re.sub("|".join(self._secrets), "<redacted>", text) if self._secrets else text

    def _raise_http_error(self, error: httpx.HTTPStatusError) -> NoReturn:
        status = error.response.status_code
        reason = self._redact(error.response.text)[:200]
        if status == 413:
            raise EmbeddingRequestTooLargeError(
                f"Embedding backend rejected the request body (413): {reason}. "
                "Configure a smaller HTTP batch budget or explicitly split the document."
            ) from error
        if status in {400, 422}:
            raise EmbeddingInputRejectedError(status, reason) from error
        unavailable = isinstance(error, _TransientGatewayError)
        if status >= 500:
            # Another 5xx may be about one input, so indexing should go on with the
            # next document, until enough of them in a row open the circuit. A
            # query has to do without its vector either way.
            unavailable |= self._record_failure() or _query_priority.get()
        message = f"Embedding service error: {status} - {reason}"
        if unavailable:
            raise EmbeddingUnavailableError(self._shown_url, 0.0, message) from error
        raise EmbeddingServiceError(message) from error

    def _retry_budget(self, interactive: bool, override: float | None) -> float:
        if override is not None:
            return override
        return self.query_retry_timeout if interactive else self.document_retry_timeout

    async def _post_attempt(
        self, client: httpx.AsyncClient, payload: dict[str, Any]
    ) -> httpx.Response:
        # HTTPX limits individual network operations, not the whole response.
        limit = asyncio.timeout(self.timeout)
        try:
            async with limit:
                return await client.post(f"{self.base_url}/v1/embeddings", json=payload)
        except TimeoutError as error:
            if not limit.expired():
                raise
            raise httpx.TimeoutException("Embedding request deadline expired") from error

    async def _send(self, payload: dict[str, Any], operation_name: str) -> httpx.Response:
        """POST a request body, retrying while the service is unavailable and the budget lasts.

        The first slot wait gets the request timeout even without retries, and a
        document request's the whole budget if that is longer: all slots being
        busy is no fault, and failing would abort the indexing run. No retry
        starts, or waits for its turn, after the budget has passed; an attempt
        under way gets its own request timeout. Document requests also wait
        for an open circuit, since indexing should outlast an outage in which
        queries of the same client gave up. A query never does.
        """
        interactive = _query_priority.get()
        budget = self._retry_budget(interactive, _retry_timeout_override.get())
        deadline = time.monotonic() + budget
        delay = _INITIAL_RETRY_DELAY
        failure: Exception | None = None
        while True:
            limit = None
            try:
                self._check_circuit()
                client = await self._get_client()
                rest = deadline - time.monotonic()
                if failure is None:
                    rest = self.timeout if interactive else max(self.timeout, rest)
                async with (
                    asyncio.timeout(rest) as limit,
                    self._request_limiter.acquire(interactive=interactive),
                ):
                    limit.reschedule(None)  # Only the wait for a slot is cut short.
                    if failure is not None and time.monotonic() > deadline:
                        break
                    self._check_circuit()  # Others may have found the service down meanwhile.
                    response = await self._post_attempt(client, payload)
                if response.is_success:
                    return response
                transient = response.status_code in {429, 502, 503, 504}
                # raise_for_status() would quote the URL with any credentials in it.
                raise (_TransientGatewayError if transient else httpx.HTTPStatusError)(
                    f"The embedding service answered {response.status_code}",
                    request=response.request,
                    response=response,
                )
            except TimeoutError as error:
                if limit is None or not limit.expired():
                    raise
                if failure is None:
                    raise EmbeddingUnavailableError(
                        self._shown_url, 0.0, "Timed out waiting for an embedding request slot"
                    ) from error
                break
            except CircuitBreakerOpenError as error:
                if interactive:
                    raise
                failure, wait = error, error.retry_after
            except (
                httpx.NetworkError,
                httpx.RemoteProtocolError,
                httpx.TimeoutException,
                _TransientGatewayError,
            ) as error:
                failure, wait = error, delay
                if isinstance(error, _TransientGatewayError):
                    wait = max(wait, _retry_after_seconds(error.response))
                delay = min(delay * 2, _MAX_RETRY_DELAY)
            if time.monotonic() + wait > deadline:
                break
            logger.warning(
                "Retrying %s in %.1fs: %s: %s",
                operation_name,
                wait,
                type(failure).__name__,
                self._redact(str(failure)),
            )
            await asyncio.sleep(wait)
        raise failure

    async def _post_embeddings(
        self, payload: dict[str, Any], count: int, operation_name: str
    ) -> list[list[float]]:
        """Send one request body with retries and validate its vectors.

        HTTP and response failures raise embedding errors; anything else propagates.
        Errors never quote the body, which may hold user content or image data.
        """
        try:
            resp = await self._send(payload, operation_name)
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            # Connection failed after all retries - record failure for circuit breaker
            self._record_failure()
            raise EmbeddingUnavailableError(
                self._shown_url,
                0.0,
                f"Cannot connect to embedding service at {self._shown_url} after retries. "
                f"Ensure the server is running with an embedding model loaded. "
                f"Error: {self._redact(str(e))}",
            ) from e
        except httpx.TimeoutException as e:
            # Timeout after all retries - record failure for circuit breaker
            self._record_failure()
            raise EmbeddingUnavailableError(
                self._shown_url,
                0.0,
                f"Embedding service timed out after {self.timeout}s (with retries). "
                f"The server may be overloaded or the batch is too large.",
            ) from e
        except httpx.HTTPStatusError as e:
            self._raise_http_error(e)
        except httpx.HTTPError as e:
            # Transport failures such as a reset connection; never quote the request body.
            self._record_failure()
            raise EmbeddingUnavailableError(
                self._shown_url,
                0.0,
                f"Embedding request to {self._shown_url} failed: "
                f"{type(e).__name__}: {self._redact(str(e))}",
            ) from e

        try:
            data = resp.json()
            vectors = self._validate_response_embeddings(data, count)
        except (KeyError, OverflowError, RecursionError, TypeError, ValueError) as error:
            raise EmbeddingServiceError(
                f"Embedding service returned an invalid response: {error}"
            ) from error
        self._record_success()
        return vectors

    async def _embed_prepared_batch(self, texts: list[str | list[int]]) -> list[list[float]]:
        """Send already formatted inputs; retries and fallback must not format again."""
        if not texts:
            return []
        payload = self._request_payload(texts, role=_request_role.get())
        try:
            return await self._post_embeddings(
                payload, len(texts), f"embed_batch({len(texts)} texts)"
            )
        except _REQUEST_ERRORS:
            raise
        except Exception as batch_error:
            # If batch fails, try one at a time to identify the problematic text
            if len(texts) > 1:
                results = []
                for i, text in enumerate(texts):
                    try:
                        single_result = await self._embed_prepared_batch([text])
                        results.extend(single_result)
                    except _REQUEST_ERRORS:
                        raise  # Preserve input rejection even in diagnostic batch fallback.
                    except Exception as e:
                        # Log and raise - don't silently use zero vectors
                        # Zero vectors corrupt search accuracy by never matching anything
                        preview = f"{text[:100]}..." if len(text) > 100 else text
                        logger.error(
                            f"Failed to embed text {i + 1}/{len(texts)}: {e}. "
                            f"Text preview: {preview!r}"
                        )
                        raise EmbeddingServiceError(
                            f"Failed to embed text: {e}. Text preview: {preview!r}"
                        ) from e
                return results
            # Single text failed - include preview for debugging
            preview = f"{texts[0][:100]}..." if len(texts[0]) > 100 else texts[0]
            raise EmbeddingServiceError(
                f"Embedding failed: {batch_error}. Text preview: {preview!r}"
            ) from batch_error

    @staticmethod
    def _validate_vector(vector: object, expected_dim: int) -> list[float]:
        if not isinstance(vector, list) or len(vector) != expected_dim:
            raise ValueError(f"expected embedding dimension {expected_dim}")
        if not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) for value in vector
        ):
            raise ValueError("embedding contains a non-numeric value")
        values = [float(value) for value in vector]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("embedding contains a non-finite value")
        return values

    def _validate_response_embeddings(
        self, payload: object, expected_count: int
    ) -> list[list[float]]:
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise ValueError("embedding response has no data list")
        items = payload["data"]
        if len(items) != expected_count:
            raise ValueError(
                f"embedding response count {len(items)} does not match {expected_count} inputs"
            )
        by_index: dict[int, object] = {}
        for item in items:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("index"), int)
                or isinstance(item.get("index"), bool)
            ):
                raise ValueError("embedding response item has no integer index")
            index = item["index"]
            if index in by_index or not 0 <= index < expected_count:
                raise ValueError(f"invalid or duplicate embedding index {index}")
            by_index[index] = item.get("embedding")

        inferred_dim = self.dim
        if inferred_dim == 0:
            first = by_index[0]
            if not isinstance(first, list) or not first:
                raise ValueError("cannot infer embedding dimension from response")
            inferred_dim = len(first)
        values = [
            self._validate_vector(by_index[index], inferred_dim) for index in range(expected_count)
        ]
        if self.dim == 0:
            self.dim = inferred_dim
        return values

    def _prepare_texts(self, texts: list[str], *, role: EmbeddingRole) -> list[str]:
        """Format and validate complete inputs. No accepted source text is discarded."""
        if role not in {"query", "document"}:
            raise ValueError(f"Unknown embedding role: {role}")
        prefix = self.query_prefix if role == "query" else self.document_prefix
        suffix = self.query_suffix if role == "query" else self.document_suffix
        prepared = []
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text:
                raise ValueError("Embedding input must be a non-empty string")
            formatted = prefix + text + suffix
            self._validate_formatted(formatted, index=index, role=role)
            prepared.append(formatted)
        return prepared

    def _validate_formatted(
        self,
        text: str,
        *,
        index: int,
        role: EmbeddingRole,
        token_count: int | None = None,
    ) -> None:
        if self._max_text_chars is not None and len(text) > self._max_text_chars:
            raise EmbeddingInputTooLongError(
                index, role, len(text), self._max_text_chars, "characters"
            )
        if self.max_input_bytes:
            size = len(text.encode("utf-8"))
            if size > self.max_input_bytes:
                raise EmbeddingInputTooLongError(
                    index, role, size, self.max_input_bytes, "UTF-8 bytes"
                )
        if self.max_input_tokens is not None or self.input_encoding == "token_ids":
            if self._cannot_reach_token_limit(text):
                return
            assert self._tokenizer is not None
            if token_count is None:
                token_count = len(
                    self._tokenizer.encode(
                        text,
                        add_special_tokens=self.tokenizer_add_special_tokens,
                    )
                )
            size = token_count + self.reserved_tokens
            if self.input_encoding == "token_ids" and token_count == 0:
                raise ValueError(f"Embedding token-ID input {index} encodes to an empty sequence")
            if self.max_input_tokens is not None and size > self.max_input_tokens:
                raise EmbeddingInputTooLongError(index, role, size, self.max_input_tokens, "tokens")

    def _cannot_reach_token_limit(self, text: str) -> bool:
        """Whether a text is short enough to skip counting its tokens.

        Besides special tokens, a tokenizer emits at most one for each byte that
        its steps make of the text (see _BYTE_GROWTH).
        """
        if self.max_input_tokens is None or self.input_encoding != "text":
            return False
        bound = _MAX_BYTE_GROWTH * len(text.encode("utf-8")) + self.reserved_tokens
        return (
            bound <= self.max_input_tokens
            and self._special_tokens is not None
            and bound + self._special_tokens <= self.max_input_tokens
        )

    @staticmethod
    def _token_boundary(encoding: Any, prefix_length: int, body_length: int, budget: int) -> int:
        """Locate a source boundary without allocating the complete token ID list."""
        mask = encoding.special_tokens_mask
        available = max(0, budget - sum(mask))
        end = 0
        for (_, token_end), special in zip(encoding.offsets, mask, strict=True):
            if special:
                continue
            if not available:
                break
            available -= 1
            if prefix_length < token_end < prefix_length + body_length:
                end = max(end, token_end - prefix_length)
        return end

    def split_text(  # noqa: PLR0912, PLR0915 - every limit bounds the same window
        self,
        text: str,
        *,
        role: EmbeddingRole = "document",
        context_prefix: str = "",
    ) -> list[EmbeddingSpan]:
        """Partition raw text into exact, independently embeddable source spans.

        Embed each ``context_prefix + span.text`` with the same role. Character
        offsets refer only to ``text``. The optional context repeats for each
        span and is included, along with the role prefix and suffix, in every limit check.
        Tokenization uses bounded windows; this guarantees coverage and valid
        spans, not the globally largest possible span for every tokenizer.
        """
        self._check_identity()
        if not isinstance(text, str) or not text:
            raise ValueError("Embedding input must be a non-empty string")
        if role not in {"query", "document"}:
            raise ValueError(f"Unknown embedding role: {role}")
        if not isinstance(context_prefix, str):
            raise ValueError("Embedding context prefix must be a string")
        prefix = (self.query_prefix if role == "query" else self.document_prefix) + context_prefix
        suffix = self.query_suffix if role == "query" else self.document_suffix
        char_budget = (
            self._max_text_chars - len(prefix) - len(suffix)
            if self._max_text_chars is not None
            else len(text)
        )
        byte_budget = self.max_input_bytes - len((prefix + suffix).encode("utf-8"))
        if char_budget <= 0 or (self.max_input_bytes and byte_budget <= 0):
            self._validate_formatted(prefix + text[:1] + suffix, index=0, role=role)
            raise ValueError("Embedding limits leave no room after the prefix and suffix")
        # A bounded work window prevents a giant retained document from creating
        # millions of tokenizer objects at once. It is not an acceptance limit.
        max_window = min(
            char_budget, (self.max_input_tokens * 8) if self.max_input_tokens else len(text)
        )
        if self.max_input_bytes:
            # Every UTF-8 character needs at least one byte. Bound the source
            # slice before encoding so byte-only limits also do linear work.
            max_window = min(max_window, byte_budget)
        if (
            len(text) <= max_window
            and (not self.max_input_bytes or len(text.encode("utf-8")) <= byte_budget)
            and self._cannot_reach_token_limit(prefix + text + suffix)
        ):
            return [EmbeddingSpan(0, len(text), text)]
        window = max_window
        frame_tokens = 0
        suffix_tokens = 0
        if self.max_input_tokens is not None:
            assert self._tokenizer is not None
            frame_tokens = len(
                self._tokenizer.encode(
                    prefix + suffix,
                    add_special_tokens=self.tokenizer_add_special_tokens,
                )
            )
            suffix_tokens = len(self._tokenizer.encode(suffix, add_special_tokens=False))
        spans: list[EmbeddingSpan] = []
        start = 0
        while start < len(text):
            body = text[start : start + window]
            if self.max_input_bytes:
                body = body.encode("utf-8")[:byte_budget].decode("utf-8", errors="ignore")
            while body and self.max_input_tokens is not None:
                assert self._tokenizer is not None
                encoding = self._tokenizer.encode(
                    prefix + body + suffix,
                    add_special_tokens=self.tokenizer_add_special_tokens,
                )
                budget = self.max_input_tokens - self.reserved_tokens
                count = len(encoding)
                if count <= budget:
                    # Reuse this exact validation, and adapt the next work
                    # window to observed density. Dense inputs should not pay
                    # for eight contexts of tokenization on every emitted span.
                    body_tokens = max(1, count - frame_tokens)
                    usable = max(1, budget - frame_tokens)
                    window = min(max_window, max(1, len(body) * usable // body_tokens))
                    break
                end = self._token_boundary(encoding, len(prefix), len(body), budget - suffix_tokens)
                # Never binary-search token counts: boundary merges can make
                # them nonmonotonic. Re-encode actual token-boundary slices.
                body = body[:end] if end else body[: len(body) // 2]
            if not body:
                self._validate_formatted(
                    prefix + text[start : start + 1] + suffix, index=len(spans), role=role
                )
                raise ValueError(
                    "Embedding limits cannot fit a source character between the prefix and suffix"
                )
            # Character and byte constraints bounded the slice above; the
            # successful encoding already checked token limits exactly.
            end = start + len(body)
            spans.append(EmbeddingSpan(start, end, body))
            start = end
        if self.input_encoding == "token_ids":
            return self._merge_tokenless_spans(text, spans, prefix=prefix, suffix=suffix, role=role)
        return spans

    def _merge_tokenless_spans(
        self,
        text: str,
        spans: list[EmbeddingSpan],
        *,
        prefix: str,
        suffix: str,
        role: EmbeddingRole,
    ) -> list[EmbeddingSpan]:
        """Retain tokenless source runs in an independently embeddable neighbor."""
        assert self._tokenizer is not None
        result: list[EmbeddingSpan] = []
        pending_start: int | None = None
        byte_budget = self.max_input_bytes - len((prefix + suffix).encode("utf-8"))

        def merge_previous(end: int) -> int | None:
            if not result:
                return None
            previous = result[-1]
            if self._max_text_chars is not None:
                char_budget = self._max_text_chars - len(prefix) - len(suffix)
                end = min(end, previous.start + char_budget)
            if self.max_input_bytes:
                end = min(end, previous.start + byte_budget)
            body = text[previous.start : end]
            if self.max_input_bytes:
                body = body.encode("utf-8")[:byte_budget].decode("utf-8", errors="ignore")
                end = previous.start + len(body)
            if end <= previous.end:
                return None
            try:
                self._validate_formatted(prefix + body + suffix, index=len(result) - 1, role=role)
            except ValueError:
                return None
            result[-1] = EmbeddingSpan(previous.start, end, body)
            return end

        for span in spans:
            count = len(
                self._tokenizer.encode(
                    prefix + span.text + suffix,
                    add_special_tokens=self.tokenizer_add_special_tokens,
                )
            )
            if not count:
                if pending_start is None:
                    pending_start = span.start
                continue
            resolved_span = span
            if pending_start is not None:
                # Resolve each run once, avoiding quadratic growing-prefix
                # encodes on whitespace ignored by the tokenizer.
                merged_end = merge_previous(span.start)
                if merged_end is not None:
                    pending_start = merged_end
                if pending_start < span.start:
                    body = text[pending_start : span.end]
                    self._validate_formatted(prefix + body + suffix, index=len(result), role=role)
                    resolved_span = EmbeddingSpan(pending_start, span.end, body)
                pending_start = None
            result.append(resolved_span)
        if pending_start is not None and merge_previous(len(text)) != len(text):
            raise ValueError(
                "Tokenless source cannot fit an embeddable span within embedding limits"
            )
        return result

    def _formatting_config(self) -> dict:
        config = {
            "profile": self.profile,
            "query_prefix": self.query_prefix,
            "document_prefix": self.document_prefix,
            "max_input_bytes": self.max_input_bytes,
            "max_input_tokens": self.max_input_tokens,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "tokenizer_add_special_tokens": self.tokenizer_add_special_tokens,
            "reserved_tokens": self.reserved_tokens,
        }
        if self.input_encoding != "text":
            config.update(
                input_encoding=self.input_encoding,
                tokenizer_implementation=self.tokenizer_implementation,
                tokenizer_version=self.tokenizer_version,
            )
        for name, default in (
            ("query_suffix", ""),
            ("document_suffix", ""),
            ("query_request_instruction", None),
            ("document_request_instruction", None),
            ("dimensions_param", None),
            ("supported_modalities", ("text",)),
            ("media_preprocessing", None),
        ):
            if (value := getattr(self, name)) != default:
                config[name] = value
        return config

    def _configured_identity(self) -> EmbeddingIdentity:
        return EmbeddingIdentity(
            model=self.model,
            namespace=self.cache_namespace,
            endpoint=self.base_url,
            dimension=self.dim,
            max_text_chars=self._max_text_chars,
            **self._formatting_config(),
        )

    def configured_identity(self) -> EmbeddingIdentity:
        """Describe an explicitly resolved configuration without contacting the backend.

        Index binding must use resolve_identity() to verify the actual output dimension.
        """
        self._check_identity()
        return self._configured_identity()

    def _check_identity(self) -> None:
        if self._identity is not None and self._configured_identity() != self._identity:
            raise EmbeddingServiceError("Embedding configuration changed on a bound client")

    def resolved_identity(self) -> EmbeddingIdentity | None:
        """Return the identity resolve_identity() fixed, without contacting the backend.

        None means it has not been resolved yet or the configuration has changed
        since, so only resolve_identity() can decide (and reject a mutation).
        """
        if self._identity is None or self._configured_identity() != self._identity:
            return None
        return self._identity

    async def resolve_identity(self) -> EmbeddingIdentity:
        """Probe the backend once before binding an index to this client.

        The uncached request also validates an explicitly configured dimension.
        It gates the first search in a process, so it takes query priority at
        the global concurrency limit. Subsequent calls retain the same
        immutable identity and reject mutation.
        """
        async with self._identity_lock:
            if not self._identity_probed:
                # A diagnostic sentence can exceed an intentionally small input
                # limit even when ordinary short documents are perfectly valid.
                token = _identity_probe.set(True)
                try:
                    await self.embed_single("x")
                finally:
                    _identity_probe.reset(token)
                self._identity = self._identity or self._configured_identity()
                self._identity_probed = True
            self._check_identity()
            assert self._identity is not None
            return self._identity

    def adopt_identity(self, identity: EmbeddingIdentity) -> None:
        """Bind an identity whose dimension a ready index already confirms, without a probe.

        Every response is still checked against that dimension, and
        resolve_identity() still probes before a new index is built.
        """
        if self._identity is None and self._configured_identity() == identity:
            self._identity = identity
        self._check_identity()

    async def discover_model_info(self) -> dict[str, Any]:
        """Ask the backend which models it serves and, where supported, its health.

        ``health`` is None when the backend has no usable ``/health`` endpoint.
        """
        client = await self._get_client()
        try:
            response = await client.get(f"{self.base_url}/v1/models")
            response.raise_for_status()
            models = [item["id"] for item in response.json()["data"]]
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            message = f"Cannot list embedding models: {self._redact(str(error))}"
            raise EmbeddingServiceError(message) from error
        health = None
        try:
            response = await client.get(f"{self.base_url}/health", timeout=min(self.timeout, 5.0))
            response.raise_for_status()
            health = response.json()
        except (httpx.HTTPError, ValueError) as error:
            logger.debug("Embedding backend health is unavailable: %s", self._redact(str(error)))
        return {
            "model": self.model,
            "model_available": self.model in models,
            "available_models": models,
            "health": health,
        }

    async def _get_embedding_cache(self) -> EmbeddingCache | None:
        """Open the opt-in persistent cache, permanently failing open per client."""
        if not self.cache_namespace or self._persistent_cache_failed:
            return None
        if self._embedding_cache is None:
            async with self._embedding_cache_init_lock:
                if self._embedding_cache is not None:
                    return self._embedding_cache
                try:
                    self._embedding_cache = await asyncio.to_thread(
                        EmbeddingCache,
                        cache_path=self._cache_path,
                        max_entries=self._cache_max_entries,
                    )
                except Exception:
                    self._persistent_cache_failed = True
                    logger.warning(
                        "Persistent embedding cache unavailable; continuing without it",
                        exc_info=True,
                    )
        return self._embedding_cache

    async def embed_single(
        self,
        text: str,
        *,
        role: EmbeddingRole = "document",
        instruction: str | None = None,
        retry_timeout: float | None = None,
    ) -> list[float]:
        """
        Embed a single text.

        Args:
            text: Text to embed
            instruction: Request "instruction" replacing the role's configured one.
            retry_timeout: See embed_batch().

        Returns:
            Embedding vector
        """
        token = _instruction_override.set(instruction) if instruction is not None else None
        try:
            results = await self.embed_batch(
                [text], role=role, **given(retry_timeout=retry_timeout)
            )
        finally:
            if token is not None:
                _instruction_override.reset(token)
        return results[0]

    def _cached_query(self, key: str) -> list[float] | None:
        vector = self._query_cache.get(key)
        if vector is not None:
            self._query_cache.move_to_end(key)  # Eviction removes the least recently used.
        return vector

    async def embed_single_cached(
        self,
        text: str,
        *,
        role: EmbeddingRole = "document",
        instruction: str | None = None,
        retry_timeout: float | None = None,
    ) -> list[float]:
        """
        Embed a single text with caching (for query use).

        Vectors are kept in memory and, when a cache namespace is configured, in
        the persistent cache, whose keys are hashes: it never stores the text.
        Concurrent calls for one text and retry budget share a request and its
        failure, if any. A cancelled caller never cancels another caller.

        Args:
            text: Text to embed
            retry_timeout: See embed_batch().

        Returns:
            Embedding vector (from cache or freshly computed)
        """
        _check_retry_timeout(retry_timeout)
        self._check_identity()
        effective = self._prepare_texts([text], role=role)[0]
        # The dimension can change while a request is in flight. The retry
        # budget, in contrast, matters only until the vector is cached.
        key = (role, instruction, effective, self._retry_budget(role == "query", retry_timeout))
        while True:
            cache_key = self._memory_cache_key(effective, role=role, instruction=instruction)
            if (cached := self._cached_query(cache_key)) is not None:
                return cached.copy()
            pending = self._query_flights.get(key)
            if pending is None:
                break
            shared = await asyncio.shield(pending)
            if isinstance(shared, Exception):
                raise _copy_request_error(shared)
            if shared is not None:
                return shared.copy()
            # The leader was cancelled or failed before it got a service result.

        pending = asyncio.get_running_loop().create_future()
        self._query_flights[key] = pending
        outcome: list[float] | Exception | None = None
        try:
            result = None
            disk_key = None
            cache = await self._get_embedding_cache()
            if cache is not None and self.dim > 0:
                disk_key = self._persistent_cache_key(effective, role=role, instruction=instruction)
                result = (await self._read_vectors(cache, [disk_key]) or {}).get(disk_key)
            if result is None:
                result = await self.embed_single(
                    text, role=role, **given(instruction=instruction, retry_timeout=retry_timeout)
                )
                if cache is not None and self.dim > 0:
                    disk_key = disk_key or self._persistent_cache_key(
                        effective, role=role, instruction=instruction
                    )
                    await self._store_vectors(cache, {disk_key: result}, wait=False)
            # Auto-detection may have resolved the dimension during this request.
            cache_key = self._memory_cache_key(effective, role=role, instruction=instruction)
            self._query_cache[cache_key] = result
            self._query_cache.move_to_end(cache_key)
            if len(self._query_cache) > self._cache_max_size:
                self._query_cache.popitem(last=False)
            outcome = result
            return result.copy()
        except _REQUEST_ERRORS as error:
            # Snapshot before the leader can add notes or other caller-specific state.
            outcome = _copy_request_error(error)
            raise
        finally:
            del self._query_flights[key]
            pending.set_result(outcome)

    def _memory_cache_key(
        self, text: str, *, role: EmbeddingRole, instruction: str | None = None
    ) -> str:
        data: dict[str, Any] = {
            **self._formatting_config(),
            "max_text_chars": self._max_text_chars,
            "endpoint": self.base_url,
            "model": self.model,
            "namespace": self.cache_namespace,
            "dim": self.dim,
            "role": role,
            "input": text,
        }
        if instruction is not None:
            data["instruction"] = instruction
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    async def _embed_batch_with_semaphore(
        self,
        batch_idx: int,
        batch: list[str | list[int]],
        semaphore: asyncio.Semaphore,
    ) -> tuple[int, list[list[float]]]:
        """Embed a batch with semaphore limiting. Returns (batch_idx, embeddings)."""
        async with semaphore:
            embeddings = await self._embed_prepared_batch(batch)
            return (batch_idx, embeddings)

    async def embed_all(
        self,
        texts: list[str],
        progress_cb: Callable[[int, int], None] | None = None,
        *,
        role: EmbeddingRole = "document",
        retry_timeout: float | None = None,
    ) -> list[list[float]]:
        """
        Embed all texts with concurrent batching.

        Args:
            texts: List of texts to embed
            progress_cb: Optional callback(completed, total) invoked after each
                batch finishes embedding, with the running count of embedded
                texts. Batches complete in arbitrary order, so `completed`
                counts texts done so far, not a prefix of the input. The final
                invocation is always (total, total).
            role: ``"query"`` requests are served before document requests at
                the cross-process global concurrency limit.
            retry_timeout: See embed_batch(). It applies to each request.

        Returns:
            List of embedding vectors in same order as input texts
        """
        _check_retry_timeout(retry_timeout)
        if not texts:
            return []

        self._check_identity()
        effective_texts = self._prepare_texts(texts, role=role)
        with _embedding_call(role, retry_timeout):
            return await self._embed_all_effective(
                effective_texts, _without_priority(progress_cb), role=role
            )

    async def _embed_all_effective(
        self,
        effective_texts: list[str],
        progress_cb: Callable[[int, int], None] | None,
        *,
        role: EmbeddingRole,
    ) -> list[list[float]]:
        """Embed prepared inputs, reusing the persistent cache when it is enabled."""
        cache = await self._get_embedding_cache()
        if cache is None:
            return await self._embed_all_uncached(
                effective_texts, progress_cb=progress_cb, role=role
            )
        if self.dim > 0:
            return await self._embed_all_cached(
                effective_texts, cache, progress_cb=progress_cb, role=role
            )
        # Keys need the dimension, which the first response resolves.
        unique_texts = list(dict.fromkeys(effective_texts))
        text_counts = Counter(effective_texts)
        write_lock = asyncio.Lock()

        async def store(start: int, vectors: list[list[float]]) -> None:
            texts = unique_texts[start : start + len(vectors)]
            keys = self._persistent_cache_keys(texts, role=role)
            await self._store_vectors(
                cache, dict(zip(keys, vectors, strict=True)), wait=role != "query", lock=write_lock
            )

        unique_embeddings = await self._embed_all_uncached(
            unique_texts,
            progress_cb=progress_cb,
            progress_weights=[text_counts[text] for text in unique_texts],
            progress_total=len(effective_texts),
            role=role,
            on_batch=store,
        )
        by_text = dict(zip(unique_texts, unique_embeddings, strict=True))
        return [by_text[text] for text in effective_texts]

    async def _embed_all_uncached(
        self,
        texts: list[str],
        progress_cb: Callable[[int, int], None] | None = None,
        *,
        progress_weights: list[int] | None = None,
        initial_completed: int = 0,
        progress_total: int | None = None,
        role: EmbeddingRole = "document",
        on_batch: Callable[[int, list[list[float]]], Awaitable[None]] | None = None,
    ) -> list[list[float]]:
        """Embed all supplied effective texts with the existing batch scheduler.

        ``on_batch`` receives each batch's start index and vectors as it completes.
        """
        total = len(texts)
        weights = progress_weights or [1] * total
        completed = initial_completed
        callback_total = progress_total if progress_total is not None else sum(weights)

        async def embed_with_progress(
            batch_start: int,
            batch: list[str | list[int]],
            semaphore: asyncio.Semaphore,
        ) -> tuple[int, list[list[float]]]:
            nonlocal completed
            result = await self._embed_batch_with_semaphore(batch_start, batch, semaphore)
            if on_batch is not None:
                await on_batch(batch_start, result[1])
            completed += sum(weights[batch_start : batch_start + len(batch)])
            if progress_cb:
                progress_cb(completed, callback_total)
            return result

        # Create batches with their indices
        batches = self._request_batches(texts, role=role)

        # Create semaphore for this call (not cached to avoid event loop binding issues)
        semaphore = asyncio.Semaphore(self.concurrency)

        # Process batches concurrently with semaphore limiting
        tasks = [embed_with_progress(batch_idx, batch, semaphore) for batch_idx, batch in batches]

        # Gather results (concurrent execution up to semaphore limit)
        results = await _gather_or_cancel(tasks)

        # Sort by batch index to maintain order
        sorted_results = sorted(results, key=lambda x: x[0])

        # Flatten embeddings in correct order
        embeddings: list[list[float]] = []
        for _, batch_embeddings in sorted_results:
            embeddings.extend(batch_embeddings)

        return embeddings

    async def _read_vectors(
        self, cache: EmbeddingCache, keys: list[str]
    ) -> dict[str, list[float]] | None:
        """Read persisted vectors; None if the cache failed and was dropped."""
        try:
            return await asyncio.to_thread(cache.get_many, keys, expected_dim=self.dim)
        except Exception:
            self._drop_persistent_cache(cache, "read")
            return None

    async def _store_vectors(
        self,
        cache: EmbeddingCache,
        entries: dict[str, list[float]],
        *,
        wait: bool = True,
        lock: asyncio.Lock | None = None,
    ) -> None:
        """Persist the vectors of a finished request, so a later failure cannot lose them."""
        async def write() -> None:
            try:
                # Serialize nonblocking writes only among siblings of one call.
                async with nullcontext() if wait or lock is None else lock:
                    if not self._persistent_cache_failed:
                        await asyncio.to_thread(
                            cache.set_many,
                            entries,
                            expected_dim=self.dim,
                            namespace=self.cache_namespace,
                            wait=wait,
                        )
            except Exception:
                self._drop_persistent_cache(cache, "write")

        writing = asyncio.create_task(write())
        try:
            await asyncio.shield(writing)
        except asyncio.CancelledError:
            # Another batch failed or the caller gave up, but these vectors are complete.
            await asyncio.wait([writing])
            raise

    def _drop_persistent_cache(self, cache: EmbeddingCache, action: str) -> None:
        logger.warning(
            "Persistent embedding cache %s failed; continuing without it", action, exc_info=True
        )
        self._persistent_cache_failed = True
        cache.close()
        self._embedding_cache = None

    def _persistent_cache_key(
        self,
        effective_text: str,
        *,
        role: EmbeddingRole = "document",
        instruction: str | None = None,
    ) -> str:
        return self._persistent_cache_keys([effective_text], role=role, instruction=instruction)[0]

    def _persistent_cache_keys(
        self,
        texts: list[str],
        *,
        role: EmbeddingRole,
        instruction: str | None = None,
    ) -> list[str]:
        """Key exact inputs to a deployment, computing its fingerprint only once.

        Query formatting and the tokenizer version count only through that input.
        """
        assert self.cache_namespace is not None
        profile = self._configured_identity().document_fingerprint
        if instruction is None:
            instruction = self._request_instruction(role)
        if instruction is not None:
            profile += f"\0{instruction}"
        keys = []
        for text in texts:
            payload = text
            if self.input_encoding == "token_ids":
                assert self._tokenizer is not None
                ids = self._tokenizer.encode(
                    text, add_special_tokens=self.tokenizer_add_special_tokens
                ).ids
                payload = json.dumps(ids)
            keys.append(
                EmbeddingCache.make_key(
                    payload,
                    namespace=self.cache_namespace,
                    model=self.model,
                    dim=self.dim,
                    role=role,
                    profile=profile,
                )
            )
        return keys

    async def _embed_all_cached(
        self,
        effective_texts: list[str],
        cache: EmbeddingCache,
        progress_cb: Callable[[int, int], None] | None = None,
        *,
        role: EmbeddingRole = "document",
    ) -> list[list[float]]:
        """Resolve cache hits and scatter each unique miss back to every input position."""
        assert self.cache_namespace is not None
        keys = self._persistent_cache_keys(effective_texts, role=role)
        unique_keys = list(dict.fromkeys(keys))
        cached = await self._read_vectors(cache, unique_keys)
        if cached is None:
            return await self._embed_all_uncached(
                effective_texts, progress_cb=progress_cb, role=role
            )
        missing_keys = [key for key in unique_keys if key not in cached]
        key_to_text = dict(zip(keys, effective_texts, strict=True))
        key_counts = Counter(keys)
        cached_count = sum(key_counts[key] for key in cached)

        if missing_keys:
            if progress_cb and cached_count:
                progress_cb(cached_count, len(keys))
            write_lock = asyncio.Lock()

            async def store(start: int, vectors: list[list[float]]) -> None:
                batch = missing_keys[start : start + len(vectors)]
                await self._store_vectors(
                    cache,
                    dict(zip(batch, vectors, strict=True)),
                    wait=role != "query",
                    lock=write_lock,
                )

            missing_vectors = await self._embed_all_uncached(
                [key_to_text[key] for key in missing_keys],
                progress_cb=progress_cb,
                progress_weights=[key_counts[key] for key in missing_keys],
                initial_completed=cached_count,
                progress_total=len(keys),
                role=role,
                on_batch=store,
            )
            cached.update(zip(missing_keys, missing_vectors, strict=True))

        result = [cached[key] for key in keys]
        if progress_cb and not missing_keys:
            progress_cb(len(result), len(result))
        return result

    # Multimodal inputs

    def supports_modality(self, modality: str) -> bool:
        return modality in self.supported_modalities

    def _check_multimodal(self, items: Sequence[MultimodalInput]) -> None:
        for index, item in enumerate(items):
            if not isinstance(item, MultimodalInput):
                raise TypeError(f"Multimodal input {index} is not a MultimodalInput")
            if accepts_multimodal(self.supported_modalities, self.input_encoding, item.modalities):
                continue
            if self.input_encoding == "token_ids":
                raise EmbeddingModalityError("Multimodal inputs cannot be sent as token IDs")
            if unsupported := sorted(item.modalities - set(self.supported_modalities)):
                raise EmbeddingModalityError(
                    f"Embedding model {self.model!r} does not accept "
                    f"{', '.join(unsupported)} input (input {index})"
                )
            raise EmbeddingModalityError(
                f"Embedding model {self.model!r} is text-only and does not accept "
                f"multimodal requests (input {index})"
            )

    def _multimodal_instruction(self, is_query: bool, instruction: str | None) -> str | None:
        if instruction is not None:
            return instruction
        if is_query:
            return self.visual_query_instruction or self.query_request_instruction
        return self.document_request_instruction

    def _multimodal_cache_key(
        self, item: MultimodalInput, *, role: EmbeddingRole, instruction: str | None
    ) -> str:
        assert self.cache_namespace is not None
        canonical: dict[str, Any] = {
            "parts": [
                {"type": "text", "text": _sanitize_text(part.text)}
                if isinstance(part, TextPart)
                else {"type": "image", "sha256": part.sha256, "mime": part.mime}
                for part in item.parts
            ]
        }
        if self.media_preprocessing is not None:
            canonical["prep"] = self.media_preprocessing
        profile = self._configured_identity().document_fingerprint
        if instruction is not None:
            profile += f"\0{instruction}"
        return EmbeddingCache.make_key(
            _PARTS_CACHE_PREFIX + json.dumps(canonical, sort_keys=True, separators=(",", ":")),
            namespace=self.cache_namespace,
            model=self.model,
            dim=self.dim,
            role=role,
            profile=profile,
        )

    @staticmethod
    async def _image_bytes(
        part: ImagePart, store: MediaStore | None, inline_bytes: Mapping[str, bytes] | None
    ) -> bytes:
        data = inline_bytes.get(part.sha256) if inline_bytes is not None else None
        if data is None:
            if store is None:
                raise EmbeddingServiceError(f"Image {part.sha256} has no media store or bytes")
            try:
                data = await asyncio.to_thread(store.read_bytes, part.sha256)
            except FileNotFoundError as error:
                raise EmbeddingServiceError(
                    f"Image {part.sha256} is missing from the media store"
                ) from error
        # Cache keys trust the digest, so the bytes must match it.
        if hashlib.sha256(data).hexdigest() != part.sha256:
            raise EmbeddingServiceError(f"Image bytes do not match digest {part.sha256}")
        return data

    async def _embed_multimodal_item(
        self,
        item: MultimodalInput,
        instruction: str | None,
        store: MediaStore | None,
        inline_bytes: Mapping[str, bytes] | None,
    ) -> list[float]:
        content: list[dict[str, Any]] = []
        for part in item.parts:
            if isinstance(part, TextPart):
                content.append({"type": "text", "text": _sanitize_text(part.text)})
                continue
            encoded = base64.b64encode(await self._image_bytes(part, store, inline_bytes))
            url = f"data:{part.mime};base64,{encoded.decode('ascii')}"
            content.append({"type": "image_url", "image_url": {"url": url}})
        payload: dict[str, Any] = {
            "model": self.model,
            "input": [{"content": content}],
            "encoding_format": "float",
        }
        if instruction is not None:
            payload["instruction"] = instruction
        if self.dimensions_param is not None:
            payload["dimensions"] = self.dimensions_param
        if _request_role.get() == "document" and self.document_priority is not None:
            payload["priority"] = self.document_priority
        if self.max_request_bytes is not None:
            size = len(httpx.Request("POST", self.base_url, json=payload).content)
            if size > self.max_request_bytes:
                raise EmbeddingRequestTooLargeError(
                    f"Multimodal embedding input needs a {size}-byte HTTP body; request limit "
                    f"is {self.max_request_bytes} bytes. Lower the media pixel limit or raise "
                    "the request byte limit."
                )
        vectors = await self._post_embeddings(payload, 1, "embed_multimodal(1 input)")
        return vectors[0]

    async def embed_multimodal(
        self,
        items: Sequence[MultimodalInput],
        *,
        is_query: bool = False,
        instruction: str | None = None,
        media_store: MediaStore | None = None,
        inline_bytes: Mapping[str, bytes] | None = None,
        retry_timeout: float | None = None,
    ) -> list[list[float]]:
        """Embed text and image inputs, one input per request.

        Image bytes come from ``inline_bytes`` (for ephemeral query images)
        before ``media_store``, which defaults to the client's store. Text parts
        are sent without role prefixes; the request instruction formats them.
        ``retry_timeout`` applies to each request (see embed_batch()).
        """
        return await self._embed_multimodal(
            list(items),
            is_query=is_query,
            instruction=instruction,
            media_store=media_store,
            inline_bytes=inline_bytes,
            retry_timeout=retry_timeout,
        )

    async def _embed_multimodal(
        self,
        items: list[MultimodalInput],
        *,
        is_query: bool,
        instruction: str | None,
        media_store: MediaStore | None,
        inline_bytes: Mapping[str, bytes] | None,
        retry_timeout: float | None,
        on_vector: Callable[[MultimodalInput, list[float]], Awaitable[None]] | None = None,
    ) -> list[list[float]]:
        """embed_multimodal(), passing each vector to ``on_vector`` as it completes."""
        _check_retry_timeout(retry_timeout)
        if not items:
            return []
        self._check_identity()
        self._check_multimodal(items)
        effective = self._multimodal_instruction(is_query, instruction)
        store = media_store or self.media_store
        semaphore = asyncio.Semaphore(self.concurrency)

        async def embed(item: MultimodalInput) -> list[float]:
            async with semaphore:
                vector = await self._embed_multimodal_item(item, effective, store, inline_bytes)
            if on_vector is not None:
                await on_vector(item, vector)
            return vector

        with _embedding_call("query" if is_query else "document", retry_timeout):
            return await _gather_or_cancel(embed(item) for item in items)

    async def embed_multimodal_single(
        self,
        item: MultimodalInput,
        *,
        is_query: bool = False,
        instruction: str | None = None,
        media_store: MediaStore | None = None,
        inline_bytes: Mapping[str, bytes] | None = None,
        retry_timeout: float | None = None,
    ) -> list[float]:
        vectors = await self.embed_multimodal(
            [item],
            is_query=is_query,
            instruction=instruction,
            media_store=media_store,
            inline_bytes=inline_bytes,
            **given(retry_timeout=retry_timeout),
        )
        return vectors[0]

    async def embed_multimodal_cached(
        self,
        items: Sequence[MultimodalInput],
        *,
        is_query: bool = False,
        instruction: str | None = None,
        media_store: MediaStore | None = None,
        inline_bytes: Mapping[str, bytes] | None = None,
        retry_timeout: float | None = None,
    ) -> list[list[float]]:
        """Like embed_multimodal(), reusing the opt-in persistent cache."""
        _check_retry_timeout(retry_timeout)
        items = list(items)
        if not items:
            return []
        self._check_identity()
        self._check_multimodal(items)
        effective = self._multimodal_instruction(is_query, instruction)
        role: EmbeddingRole = "query" if is_query else "document"

        def key(item: MultimodalInput) -> str:
            return self._multimodal_cache_key(item, role=role, instruction=effective)

        cache = await self._get_embedding_cache()
        cached: dict[str, list[float]] = {}
        # Keys need the dimension, which the first response may resolve.
        if cache is not None and self.dim > 0:
            cached = await self._read_vectors(cache, list(dict.fromkeys(map(key, items)))) or {}
        write_lock = asyncio.Lock()

        async def store(item: MultimodalInput, vector: list[float]) -> None:
            if cache is not None:
                await self._store_vectors(
                    cache, {key(item): vector}, wait=not is_query, lock=write_lock
                )

        # Without hits, keys are unneeded, and they need a cache and a resolved dimension.
        missing = list(
            dict.fromkeys(item for item in items if not cached or key(item) not in cached)
        )
        vectors = await self._embed_multimodal(
            missing,
            is_query=is_query,
            instruction=effective,
            media_store=media_store,
            inline_bytes=inline_bytes,
            retry_timeout=retry_timeout,
            on_vector=store,
        )
        fresh = dict(zip(missing, vectors, strict=True))
        return [fresh[item] if item in fresh else cached[key(item)] for item in items]

    async def embed_multimodal_single_cached(
        self,
        item: MultimodalInput,
        *,
        is_query: bool = False,
        instruction: str | None = None,
        media_store: MediaStore | None = None,
        inline_bytes: Mapping[str, bytes] | None = None,
        retry_timeout: float | None = None,
    ) -> list[float]:
        vectors = await self.embed_multimodal_cached(
            [item],
            is_query=is_query,
            instruction=instruction,
            media_store=media_store,
            inline_bytes=inline_bytes,
            **given(retry_timeout=retry_timeout),
        )
        return vectors[0]


class _SyncAsyncBridge:
    """Run async embedding coroutines from synchronous code on one persistent loop."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="vector-core-sync-embedding",
            daemon=True,
        )
        self._closed = False
        self._thread.start()

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def run(self, coro: Coroutine[Any, Any, T]) -> T:
        if self._closed:
            raise RuntimeError("sync embedding bridge is closed")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5.0)
        self._loop.close()


class SyncEmbeddingClient:
    """Synchronous facade for :class:`EmbeddingClient`.

    `EmbeddingClient` owns an `httpx.AsyncClient`, so repeatedly wrapping calls
    with `asyncio.run()` can bind internal async resources to short-lived event
    loops. This facade keeps a single background event loop for the lifetime of
    the client and closes the async client on that same loop.
    """

    def __init__(  # noqa: PLR0917
        self,
        base_url: str | None = None,
        model: str | None = None,
        batch_size: int | None = None,
        timeout: float | None = None,
        concurrency: int | None = None,
        dim: int | None = None,
        cache_namespace: str | None = None,
        cache_path: Path | None = None,
        global_concurrency: int | None = None,
        limiter_dir: Path | None = None,
        *,
        profile: str | None = None,
        query_instruction: str | None = None,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        max_input_bytes: int | None = None,
        tokenizer_path: Path | None = None,
        max_input_tokens: int | None = None,
        max_text_chars: int | None = None,
        tokenizer_add_special_tokens: bool | None = None,
        reserved_tokens: int | None = None,
        max_request_bytes: int | None = None,
        input_encoding: Literal["text", "token_ids"] | None = None,
        query_suffix: str | None = None,
        document_suffix: str | None = None,
        query_request_instruction: str | None = None,
        document_request_instruction: str | None = None,
        dimensions_param: int | None = None,
        api_key: str | None = None,
        document_retry_timeout: float | None = None,
        query_retry_timeout: float | None = None,
    ) -> None:
        self._client = EmbeddingClient(
            base_url=base_url,
            model=model,
            batch_size=batch_size,
            timeout=timeout,
            concurrency=concurrency,
            dim=dim,
            cache_namespace=cache_namespace,
            cache_path=cache_path,
            global_concurrency=global_concurrency,
            limiter_dir=limiter_dir,
            profile=profile,
            query_instruction=query_instruction,
            query_prefix=query_prefix,
            document_prefix=document_prefix,
            max_input_bytes=max_input_bytes,
            tokenizer_path=tokenizer_path,
            max_input_tokens=max_input_tokens,
            max_text_chars=max_text_chars,
            tokenizer_add_special_tokens=tokenizer_add_special_tokens,
            reserved_tokens=reserved_tokens,
            max_request_bytes=max_request_bytes,
            input_encoding=input_encoding,
            query_suffix=query_suffix,
            document_suffix=document_suffix,
            query_request_instruction=query_request_instruction,
            document_request_instruction=document_request_instruction,
            dimensions_param=dimensions_param,
            api_key=api_key,
            document_retry_timeout=document_retry_timeout,
            query_retry_timeout=query_retry_timeout,
        )
        self._bridge = _SyncAsyncBridge()

    @property
    def base_url(self) -> str:
        return self._client.base_url

    @property
    def model(self) -> str:
        return self._client.model

    @property
    def dim(self) -> int:
        return self._client.dim

    def configured_identity(self) -> EmbeddingIdentity:
        return self._client.configured_identity()

    def resolve_identity(self) -> EmbeddingIdentity:
        return self._bridge.run(self._client.resolve_identity())

    def discover_model_info(self) -> dict[str, Any]:
        return self._bridge.run(self._client.discover_model_info())

    def split_text(
        self,
        text: str,
        *,
        role: EmbeddingRole = "document",
        context_prefix: str = "",
    ) -> list[EmbeddingSpan]:
        return self._client.split_text(text, role=role, context_prefix=context_prefix)

    def embed_batch(
        self,
        texts: list[str],
        *,
        role: EmbeddingRole = "document",
        retry_timeout: float | None = None,
    ) -> list[list[float]]:
        return self._bridge.run(
            self._client.embed_batch(texts, role=role, **given(retry_timeout=retry_timeout))
        )

    def embed_single(
        self,
        text: str,
        *,
        role: EmbeddingRole = "document",
        instruction: str | None = None,
        retry_timeout: float | None = None,
    ) -> list[float]:
        return self._bridge.run(
            self._client.embed_single(
                text, role=role, instruction=instruction, **given(retry_timeout=retry_timeout)
            )
        )

    def embed_single_cached(
        self,
        text: str,
        *,
        role: EmbeddingRole = "document",
        instruction: str | None = None,
        retry_timeout: float | None = None,
    ) -> list[float]:
        return self._bridge.run(
            self._client.embed_single_cached(
                text, role=role, instruction=instruction, **given(retry_timeout=retry_timeout)
            )
        )

    def embed_all(
        self,
        texts: list[str],
        progress_cb: Callable[[int, int], None] | None = None,
        *,
        role: EmbeddingRole = "document",
        retry_timeout: float | None = None,
    ) -> list[list[float]]:
        return self._bridge.run(
            self._client.embed_all(
                texts, progress_cb=progress_cb, role=role, **given(retry_timeout=retry_timeout)
            )
        )

    def close(self) -> None:
        if self._bridge._closed:
            return
        self._bridge.run(self._client.close())
        self._bridge.close()

    def __enter__(self) -> "SyncEmbeddingClient":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
