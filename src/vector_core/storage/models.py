"""Qdrant REST fields used by vector-core and its consumers."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime
from enum import StrEnum
from types import SimpleNamespace
from typing import Any
from uuid import UUID

from vector_core.embeddings.sparse import SparseVector as SparseVector  # noqa: PLC0414


def _default(value: Any) -> Any:
    if is_dataclass(value):
        return {f.name: v for f in fields(value) if (v := getattr(value, f.name)) is not None}
    if isinstance(value, (datetime, date)):
        return value.isoformat().replace("+00:00", "Z")
    if isinstance(value, SimpleNamespace):
        return vars(value)
    if isinstance(value, UUID):
        return str(value)
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_unset=True)
    raise TypeError(f"Cannot encode {type(value).__name__} as Qdrant JSON")


def _clean_payload(item: dict[str, Any]) -> dict[str, Any]:
    for key in ("payload", "payloads"):
        if key in item:
            item[key] = json.loads(json.dumps(item[key]), parse_constant=lambda _: None)
    return item


def encode(value: Any) -> bytes:
    """Omit absent model fields, but preserve nulls inside payload dictionaries."""
    try:
        return json.dumps(
            value, default=_default, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    except ValueError:
        # The SDK maps nonfinite payload numbers to null. Keep rejecting them in
        # vectors and filters, without a Python traversal on the normal path.
        clean = json.loads(json.dumps(value, default=_default), object_hook=_clean_payload)
        return json.dumps(
            clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()


class Distance(StrEnum):
    COSINE = "Cosine"
    DOT = "Dot"


class WriteOrdering(StrEnum):
    STRONG = "strong"


class UpdateStatus(StrEnum):
    COMPLETED = "completed"
    ACKNOWLEDGED = "acknowledged"


class PayloadSchemaType(StrEnum):
    KEYWORD = "keyword"
    TEXT = "text"
    BOOL = "bool"
    FLOAT = "float"
    INTEGER = "integer"
    DATETIME = "datetime"
    GEO = "geo"
    UUID = "uuid"


class TokenizerType(StrEnum):
    WORD = "word"
    PREFIX = "prefix"


class TextIndexType(StrEnum):
    TEXT = "text"


class Fusion(StrEnum):
    RRF = "rrf"


@dataclass
class TextIndexParams:
    type: TextIndexType
    tokenizer: TokenizerType | None = None
    lowercase: bool | None = None
    phrase_matching: bool | None = None
    min_token_len: int | None = None
    max_token_len: int | None = None


PayloadSchemaParams = TextIndexParams | dict[str, Any]


@dataclass
class VectorParams:
    size: int
    distance: Distance


@dataclass
class SparseVectorParams:
    pass


@dataclass
class PointVectors:
    id: int | str | UUID
    vector: Any


@dataclass
class PointStruct(PointVectors):
    payload: dict[str, Any] | None = None


@dataclass
class Record:
    id: int | str | UUID
    payload: dict[str, Any] | None = None
    vector: Any = None
    shard_key: Any = None
    order_value: Any = None


@dataclass(kw_only=True)
class ScoredPoint(Record):
    version: int
    score: float


@dataclass
class QueryResponse:
    points: list[ScoredPoint]


@dataclass
class PointGroup:
    id: int | str
    hits: list[ScoredPoint]


@dataclass
class GroupsResult:
    groups: list[PointGroup]


@dataclass
class MatchValue:
    value: str | int | bool


@dataclass
class MatchAny:
    any: list[str] | list[int]


@dataclass
class MatchPhrase:
    phrase: str


@dataclass
class Range:
    gt: float | None = None
    gte: float | None = None
    lt: float | None = None
    lte: float | None = None


@dataclass
class DatetimeRange:
    gte: datetime | None = None
    lt: datetime | None = None


@dataclass
class FieldCondition:
    key: str
    match: MatchValue | MatchAny | MatchPhrase | None = None
    range: Range | DatetimeRange | None = None


@dataclass
class HasIdCondition:
    has_id: list[Any]


@dataclass
class HasVectorCondition:
    has_vector: str


@dataclass
class PayloadField:
    key: str


@dataclass
class IsEmptyCondition:
    is_empty: PayloadField


@dataclass
class Filter:
    must: list[Condition] | None = None
    must_not: list[Condition] | None = None
    should: list[Condition] | None = None


Condition = FieldCondition | HasIdCondition | HasVectorCondition | IsEmptyCondition | Filter


@dataclass
class PointIdsList:
    points: list[Any]


@dataclass
class FilterSelector:
    filter: Filter


@dataclass
class Prefetch:
    query: Any
    using: str
    limit: int
    filter: Filter | None = None


@dataclass
class Rrf:
    k: int


@dataclass
class RrfQuery:
    rrf: Rrf


@dataclass
class FusionQuery:
    fusion: Fusion


@dataclass
class CreateAlias:
    collection_name: str
    alias_name: str


@dataclass
class CreateAliasOperation:
    create_alias: CreateAlias


@dataclass
class DeleteAlias:
    alias_name: str


@dataclass
class DeleteAliasOperation:
    delete_alias: DeleteAlias
