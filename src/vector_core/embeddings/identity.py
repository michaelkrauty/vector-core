"""Explicit identity of one dense embedding space."""

import dataclasses
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from vector_core.config import normalize_modalities
from vector_core.embeddings.cache import EMBEDDING_PREPROCESSING_VERSION


def _preprocessing_copy(value: object) -> dict[str, Any] | None:
    """A private JSON copy, so mutating the caller's dict cannot change an identity."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("Embedding media preprocessing must be an object or None")
    try:
        copied: dict[str, Any] = json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("Embedding media preprocessing must be JSON") from error
    return copied


@dataclass(frozen=True)
class EmbeddingIdentity:
    """A deployment assertion, not an inferred fingerprint of server weights.

    Change ``namespace`` whenever a model alias points to different weights or
    serving behavior. The embeddings protocol cannot attest that revision.
    """

    model: str
    namespace: str | None
    endpoint: str
    dimension: int
    preprocessing: str = EMBEDDING_PREPROCESSING_VERSION
    max_text_chars: int | None = None
    profile: str = "raw"
    query_prefix: str = ""
    document_prefix: str = ""
    max_input_bytes: int = 0
    max_input_tokens: int | None = None
    tokenizer_fingerprint: str | None = None
    tokenizer_add_special_tokens: bool = True
    reserved_tokens: int = 0
    endpoint_auth_fingerprint: str | None = None
    input_encoding: str = "text"
    tokenizer_implementation: str | None = None
    tokenizer_version: str | None = None
    query_suffix: str = ""
    document_suffix: str = ""
    query_request_instruction: str | None = None
    document_request_instruction: str | None = None
    dimensions_param: int | None = None
    supported_modalities: tuple[str, ...] = ("text",)
    # Unhashable, so left out of the hash; equality still compares it.
    media_preprocessing: dict[str, Any] | None = dataclasses.field(default=None, hash=False)

    def __post_init__(self) -> None:  # noqa: PLR0912 - validate persisted identity at the boundary
        if not isinstance(self.model, str) or not isinstance(self.endpoint, str):
            raise ValueError("Embedding identity model and endpoint must be strings")
        if self.namespace is not None and not isinstance(self.namespace, str):
            raise ValueError("Embedding identity namespace must be a string or None")
        if type(self.dimension) is not int or self.dimension <= 0:
            raise ValueError("Embedding identity requires a resolved positive dimension")
        if self.max_text_chars is not None and (
            type(self.max_text_chars) is not int or self.max_text_chars <= 0
        ):
            raise ValueError("Embedding identity requires a positive text limit")
        if type(self.tokenizer_add_special_tokens) is not bool:
            raise ValueError("Embedding tokenizer special-token policy must be a bool")
        if type(self.reserved_tokens) is not int or self.reserved_tokens < 0:
            raise ValueError("Embedding reserved token count must be non-negative")
        if not isinstance(self.preprocessing, str) or not self.preprocessing:
            raise ValueError("Embedding identity requires a preprocessing version")
        if self.profile not in {"raw", "qwen3", "nemotron3"}:
            raise ValueError("Unknown embedding formatting profile")
        if not isinstance(self.query_prefix, str) or not isinstance(self.document_prefix, str):
            raise ValueError("Embedding identity prefixes must be strings")
        if not isinstance(self.query_suffix, str) or not isinstance(self.document_suffix, str):
            raise ValueError("Embedding identity suffixes must be strings")
        for instruction in (self.query_request_instruction, self.document_request_instruction):
            if instruction is not None and not isinstance(instruction, str):
                raise ValueError("Embedding request instructions must be strings or None")
        if self.dimensions_param is not None and (
            type(self.dimensions_param) is not int or self.dimensions_param <= 0
        ):
            raise ValueError("Embedding dimensions parameter must be a positive integer")
        if type(self.max_input_bytes) is not int or self.max_input_bytes < 0:
            raise ValueError("Embedding identity requires a non-negative byte limit")
        if self.max_input_tokens is not None and (
            type(self.max_input_tokens) is not int or self.max_input_tokens <= 0
        ):
            raise ValueError("Embedding identity requires a positive token limit")
        if self.endpoint_auth_fingerprint is not None and (
            not isinstance(self.endpoint_auth_fingerprint, str)
            or re.fullmatch(r"[0-9a-f]{64}", self.endpoint_auth_fingerprint) is None
        ):
            raise ValueError("Embedding endpoint auth fingerprint must be a SHA-256 digest")
        if not isinstance(self.input_encoding, str) or self.input_encoding not in {
            "text",
            "token_ids",
        }:
            raise ValueError("Unknown embedding input encoding")
        if self.input_encoding == "token_ids":
            if (
                not isinstance(self.tokenizer_fingerprint, str)
                or re.fullmatch(r"[0-9a-f]{64}", self.tokenizer_fingerprint) is None
            ):
                raise ValueError("Token-ID embedding identity requires a tokenizer SHA-256 digest")
            if not all(
                isinstance(value, str) and value.strip()
                for value in (self.tokenizer_implementation, self.tokenizer_version)
            ):
                raise ValueError(
                    "Token-ID embedding identity requires tokenizer implementation/version"
                )
        elif self.tokenizer_implementation is not None or self.tokenizer_version is not None:
            raise ValueError("Tokenizer implementation/version identity is only used for token IDs")
        object.__setattr__(
            self, "supported_modalities", normalize_modalities(self.supported_modalities)
        )
        object.__setattr__(
            self, "media_preprocessing", _preprocessing_copy(self.media_preprocessing)
        )
        endpoint = self.endpoint.rstrip("/")
        parsed = urlsplit(endpoint)
        if "@" in parsed.netloc:
            userinfo, _, host = parsed.netloc.rpartition("@")
            # Persist only an opaque discriminator; the HTTP client retains its original URL.
            object.__setattr__(
                self, "endpoint_auth_fingerprint", hashlib.sha256(userinfo.encode()).hexdigest()
            )
            endpoint = urlunsplit(parsed._replace(netloc=host))
        object.__setattr__(self, "endpoint", endpoint)
        object.__setattr__(self, "namespace", self.namespace or None)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        # Keep unauthenticated identities compatible with existing manifests and cache keys.
        if self.endpoint_auth_fingerprint is None:
            value.pop("endpoint_auth_fingerprint")
        # Existing text-mode generations and cache entries keep their exact identity.
        if self.input_encoding == "text":
            for field in ("input_encoding", "tokenizer_implementation", "tokenizer_version"):
                value.pop(field)
        # Likewise for identities that predate these options.
        for field, default in (
            ("query_suffix", ""),
            ("document_suffix", ""),
            ("query_request_instruction", None),
            ("document_request_instruction", None),
            ("dimensions_param", None),
            ("supported_modalities", ("text",)),
            ("media_preprocessing", None),
        ):
            if value[field] == default:
                value.pop(field)
        return value

    def document_identity_dict(self) -> dict[str, Any]:
        """Return only the fields that affect stored document vectors.

        Modalities are excluded: enabling images leaves existing text vectors valid.
        """
        value = self.to_dict()
        for field in (
            "query_prefix",
            "query_suffix",
            "query_request_instruction",
            "profile",
            "tokenizer_implementation",
            "tokenizer_version",
            "supported_modalities",
            "media_preprocessing",
        ):
            value.pop(field, None)
        # Without a namespace, only the endpoint tells two deployments apart.
        if self.namespace is not None:
            value.pop("endpoint")
            value.pop("endpoint_auth_fingerprint", None)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EmbeddingIdentity":
        return cls(**value)

    def supports_modality(self, modality: str) -> bool:
        return modality in self.supported_modalities

    @property
    def fingerprint(self) -> str:
        return self._digest(self.to_dict())

    @property
    def document_fingerprint(self) -> str:
        """Identify the stored document vectors, whatever formats or serves queries."""
        return self._digest(self.document_identity_dict())

    def matches_document_space(self, other: "EmbeddingIdentity") -> bool:
        """Whether document vectors stored under either identity are interchangeable."""
        return (
            self.fingerprint == other.fingerprint
            or self.document_fingerprint == other.document_fingerprint
        )

    @staticmethod
    def _digest(value: dict[str, Any]) -> str:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode()).hexdigest()
