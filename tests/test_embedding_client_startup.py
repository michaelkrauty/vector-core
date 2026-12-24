"""A new client parses its tokenizer and probes the backend only when it has to."""

import hashlib
import json
import sys
import unicodedata
from collections.abc import AsyncIterator, Callable
from itertools import product
from pathlib import Path
from typing import Any

import httpx
import pytest
from qdrant_client import AsyncQdrantClient
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers, processors

from vector_core.embeddings.client import (
    _BYTE_GROWTH,
    EmbeddingClient,
    EmbeddingInputTooLongError,
    EmbeddingSpan,
)
from vector_core.settings import settings
from vector_core.storage.embedding_migration import ensure_embedding_collection
from vector_core.storage.qdrant import QdrantStorage


def test_identity_hashes_tokenizer_without_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "tokenizer.json"
    path.write_text("not a tokenizer")
    client = EmbeddingClient(
        base_url="http://example.test",
        model="model",
        dim=2,
        tokenizer_path=path,
        global_concurrency=0,
    )

    def fail(_: str) -> None:
        pytest.fail("tokenizer parsed during identity construction")

    monkeypatch.setattr(Tokenizer, "from_str", fail)
    before = client.configured_identity().fingerprint
    path.write_text("different tokenizer bytes")
    other = EmbeddingClient(
        base_url="http://example.test",
        model="model",
        dim=2,
        tokenizer_path=path,
        global_concurrency=0,
    )
    assert other.configured_identity().fingerprint != before


@pytest.fixture
async def collection_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[QdrantStorage, Callable[..., EmbeddingClient], list[str]]]:
    monkeypatch.setattr(settings, "cache_dir", tmp_path)
    storage = QdrantStorage(url="http://isolated.invalid", embedding_dim=2)
    storage._client = AsyncQdrantClient(location=":memory:")
    clients: list[EmbeddingClient] = []
    events: list[str] = []
    create_collection = storage.create_collection

    async def create(*args: Any, **kwargs: Any) -> Any:
        events.append("create")
        return await create_collection(*args, **kwargs)

    monkeypatch.setattr(storage, "create_collection", create)

    def make_client(dim: int = 2) -> EmbeddingClient:
        def respond(request: httpx.Request) -> httpx.Response:
            assert json.loads(request.content)["input"] == ["x"]
            events.append("probe")
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 2.0]}]})

        client = EmbeddingClient(
            base_url="http://example.test",
            model="model",
            profile="raw",
            dim=dim,
            global_concurrency=0,
            cache_path=tmp_path / f"cache-{len(clients)}",
        )
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        clients.append(client)
        return client

    yield storage, make_client, events
    for client in clients:
        await client.close()
    await storage.close()


async def resolve_text(payload: dict[str, Any]) -> str | None:
    return None


async def test_ready_explicit_dimension_does_not_probe(
    collection_setup: tuple[QdrantStorage, Callable[..., EmbeddingClient], list[str]],
) -> None:
    storage, make_client, events = collection_setup
    first = await ensure_embedding_collection(storage, "corpus", make_client(), resolve_text)
    events.clear()
    bound = await ensure_embedding_collection(storage, "corpus", make_client(), resolve_text)
    assert bound.physical_name == first.physical_name
    assert events == []


async def test_ready_auto_dimension_probes(
    collection_setup: tuple[QdrantStorage, Callable[..., EmbeddingClient], list[str]],
) -> None:
    storage, make_client, events = collection_setup
    first = await ensure_embedding_collection(storage, "corpus", make_client(), resolve_text)
    events.clear()
    client = make_client(dim=0)
    bound = await ensure_embedding_collection(storage, "corpus", client, resolve_text)
    assert bound.physical_name == first.physical_name
    assert client.dim == 2
    assert events == ["probe"]


async def test_new_collection_probes_before_creation(
    collection_setup: tuple[QdrantStorage, Callable[..., EmbeddingClient], list[str]],
) -> None:
    storage, make_client, events = collection_setup
    await ensure_embedding_collection(storage, "corpus", make_client(), resolve_text)
    assert events == ["probe", "create"]


async def test_ready_client_probes_before_building_another_generation(
    collection_setup: tuple[QdrantStorage, Callable[..., EmbeddingClient], list[str]],
) -> None:
    storage, make_client, events = collection_setup
    await ensure_embedding_collection(storage, "corpus", make_client(), resolve_text)
    await storage.create_collection("legacy", dense_dim=2)
    client = make_client()
    events.clear()
    await ensure_embedding_collection(storage, "corpus", client, resolve_text)
    assert events == []
    generation = await ensure_embedding_collection(storage, "legacy", client, resolve_text)
    assert generation.physical_name != "legacy"
    assert events == ["probe", "create"]


# Texts too short to reach the token limit


def save_tokenizer(
    path: Path,
    *,
    template: str | None = None,
    normalizer: normalizers.Normalizer | None = None,
) -> Path:
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "[S]": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    if normalizer is not None:
        tokenizer.normalizer = normalizer
    if template is not None:
        tokenizer.post_processor = processors.TemplateProcessing(
            single=template.split(), special_tokens=[("[S]", 2)]
        )
    tokenizer.save(str(path))
    return path


def limited_client(tokenizer: Path, limit: int, **options: Any) -> EmbeddingClient:
    return EmbeddingClient(
        base_url="http://example.test",
        model="model",
        dim=2,
        profile="raw",
        tokenizer_path=tokenizer,
        max_input_tokens=limit,
        global_concurrency=0,
        cache_path=tokenizer.with_name("embeddings.db"),
        **options,
    )


def fail_to_parse(_: str) -> None:
    raise RuntimeError("tokenizer parsed")


def test_shortcut_ends_where_the_measured_overhead_could_reach_the_limit(tmp_path: Path) -> None:
    path = save_tokenizer(tmp_path / "tokenizer.json", template="[S] $A [S]")
    client = limited_client(path, 16 * 2 + 2 + 5, reserved_tokens=5)
    assert client._cannot_reach_token_limit("é")
    assert not client._cannot_reach_token_limit("éa")
    assert not limited_client(path, 16 * 2 + 2 + 4, reserved_tokens=5)._cannot_reach_token_limit(
        "é"
    )


@pytest.mark.parametrize(
    ("template", "normalizer"),
    [
        ("$A " + "[S] " * 280, None),
        ("$A " * 300, None),
        (None, normalizers.Replace("a", "a " * 300)),
        (None, normalizers.Sequence([normalizers.NFC(), normalizers.Replace("a", "a " * 300)])),
    ],
    ids=["special tokens", "repeated input", "replacement", "nested replacement"],
)
def test_no_tokenizer_can_exceed_the_limit_through_the_shortcut(
    tmp_path: Path, template: str | None, normalizer: normalizers.Normalizer | None
) -> None:
    path = save_tokenizer(tmp_path / "tokenizer.json", template=template, normalizer=normalizer)
    client = limited_client(path, 272)
    with pytest.raises(EmbeddingInputTooLongError):
        client._prepare_texts(["a"], role="document")
    with pytest.raises(ValueError):
        client.split_text("a")


BYTES = {char: index for index, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
FALLBACK = {f"<0x{byte:02X}>": byte for byte in range(256)}


@pytest.mark.parametrize(
    ("text", "limit", "model", "normalizer", "pre_tokenizer"),
    [
        (
            *("a", 16, models.BPE(BYTES, []), None),
            pre_tokenizers.Sequence([pre_tokenizers.ByteLevel()] * 6),
        ),
        (
            *("\u4e2d", 48, models.BPE(BYTES, [])),
            normalizers.Sequence([normalizers.BertNormalizer()] * 25),
            pre_tokenizers.ByteLevel(),
        ),
        (
            *("\ufdfa", 48, models.BPE(FALLBACK, [], byte_fallback=True), normalizers.NFKC()),
            pre_tokenizers.Sequence(
                [pre_tokenizers.Split(Regex("."), "isolated"), pre_tokenizers.Metaspace()]
            ),
        ),
        (
            *("a", 16, models.BPE(FALLBACK, [], byte_fallback=True, end_of_word_suffix="_" * 20)),
            *(None, None),
        ),
    ],
    ids=["pre-tokenizers", "normalizers", "both", "affix"],
)
def test_text_that_grows_too_much_is_always_tokenized(  # noqa: PLR0917
    tmp_path: Path,
    text: str,
    limit: int,
    model: models.Model,
    normalizer: normalizers.Normalizer | None,
    pre_tokenizer: pre_tokenizers.PreTokenizer | None,
) -> None:
    tokenizer = Tokenizer(model)
    if normalizer is not None:
        tokenizer.normalizer = normalizer
    if pre_tokenizer is not None:
        tokenizer.pre_tokenizer = pre_tokenizer
    assert limit == 16 * len(text.encode()) < len(tokenizer.encode(text))
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    client = limited_client(path, limit, cache_namespace="n")
    with pytest.raises(EmbeddingInputTooLongError):
        client._prepare_texts([text], role="document")
    assert [path.name for path in tmp_path.iterdir()] == ["tokenizer.json"]


def test_template_may_multiply_the_output_of_another(tmp_path: Path) -> None:
    """The second one is given two sequences once the first one has added a token."""
    path = save_tokenizer(tmp_path / "tokenizer.json")
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.post_processor = processors.Sequence(
        [
            processors.TemplateProcessing(single="$A [S]", special_tokens=[("[S]", 2)]),
            processors.TemplateProcessing(single="$A", pair="$A " * 50 + "$B"),
        ]
    )
    tokenizer.save(str(path))
    assert len(tokenizer.encode("a")) > 17
    with pytest.raises(EmbeddingInputTooLongError):
        limited_client(path, 17)._prepare_texts(["a"], role="document")


def test_no_step_makes_more_bytes_than_listed() -> None:
    """Of any character on its own, which is where each of them makes the most of a byte."""
    changing = [
        char
        for char in map(chr, [*range(1, 0xD800), *range(0xE000, sys.maxunicode + 1)])
        if char != unicodedata.normalize("NFKD", char) or char != char.lower()
    ]
    bert = [
        normalizers.BertNormalizer(
            clean_text=clean, handle_chinese_chars=chinese, strip_accents=accents, lowercase=lower
        )
        for clean, chinese, accents, lower in product(
            (True, False), (True, False), (True, False, None), (True, False)
        )
    ]
    for step in [
        *(normalizers.NFC(), normalizers.NFD(), normalizers.NFKC(), normalizers.NFKD()),
        *(normalizers.Lowercase(), normalizers.Strip(), normalizers.StripAccents(), *bert),
    ]:
        listed = _BYTE_GROWTH[type(step).__name__]
        assert all(
            len(step.normalize_str(char).encode()) <= listed * len(char.encode())
            for char in [*changing, "a", " ", "\u4e2d"]
        )
    for pre_tokenizer in [
        pre_tokenizers.ByteLevel(add_prefix_space=True),
        pre_tokenizers.Metaspace(replacement="\U0001f600", prepend_scheme="always"),
    ]:
        listed = _BYTE_GROWTH[type(pre_tokenizer).__name__]
        for text in map(chr, range(1, 0x800)):
            parts = [part for part, _ in pre_tokenizer.pre_tokenize_str(text)]
            assert len("".join(parts).encode()) <= listed * len(text.encode())


def test_vocabulary_without_a_token_for_unknown_text(tmp_path: Path) -> None:
    path = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"known": 0}, unk_token="[UNK]")).save(str(path))
    client = limited_client(path, 100)
    assert client._prepare_texts(["known"], role="document") == ["known"]
    assert client.split_text("known") == [EmbeddingSpan(0, 5, "known")]


def test_memory_never_replaces_a_tokenizer(tmp_path: Path) -> None:
    directory = tmp_path / "tokenizer-overhead"
    directory.mkdir()
    path = save_tokenizer(directory / "tokenizer.json")
    content = path.read_bytes()
    path = path.rename(directory / f"{hashlib.sha256(content).hexdigest()}.json")
    client = limited_client(path, 60, cache_namespace="n")
    client._cache_path = tmp_path / "embeddings.db"
    assert client._cannot_reach_token_limit("a")
    assert path.read_bytes() == content


def test_overhead_is_remembered_for_the_next_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = save_tokenizer(tmp_path / "tokenizer.json", template="$A [S]")
    limited_client(path, 60, cache_namespace="n").split_text("a")

    monkeypatch.setattr(Tokenizer, "from_str", fail_to_parse)
    client = limited_client(path, 60, cache_namespace="n")
    assert client._prepare_texts(["a"], role="document") == ["a"]
    assert [span.text for span in client.split_text("a")] == ["a"]
    with pytest.raises(ValueError, match="tokenizer parsed"):
        client._prepare_texts(["aaaa"], role="document")

    # Another tokenizer has not been measured, and nothing is written without a cache.
    for unknown in (
        limited_client(save_tokenizer(tmp_path / "other.json"), 60, cache_namespace="n"),
        limited_client(path, 60),
    ):
        with pytest.raises(ValueError, match="tokenizer parsed"):
            unknown._prepare_texts(["a"], role="document")


def test_nothing_is_written_without_a_cache(tmp_path: Path) -> None:
    client = limited_client(save_tokenizer(tmp_path / "tokenizer.json"), 60)
    assert client._cannot_reach_token_limit("a")
    assert [path.name for path in tmp_path.iterdir()] == ["tokenizer.json"]


@pytest.mark.parametrize("content", ["", "{", "[]", "{}", '{"special_tokens": -1}'])
def test_damaged_memory_is_measured_again(tmp_path: Path, content: str) -> None:
    path = save_tokenizer(tmp_path / "tokenizer.json", template="$A " + "[S] " * 280)
    limited_client(path, 272, cache_namespace="n")._cannot_reach_token_limit("a")
    [memory] = tmp_path.glob("tokenizer-overhead/*")
    assert json.loads(memory.read_text()) == {"special_tokens": 280}
    memory.write_text(content)
    client = limited_client(path, 272, cache_namespace="n")
    assert not client._cannot_reach_token_limit("a")
    assert client._special_tokens == 280


def test_unwritable_cache_directory_does_not_matter(tmp_path: Path) -> None:
    path = save_tokenizer(tmp_path / "tokenizer.json")
    client = limited_client(path, 60, cache_namespace="n")
    client._cache_path = path / "embeddings.db"  # Below a file, so nothing can be created there
    assert client._cannot_reach_token_limit("a")


def test_text_over_shortcut_bound_still_obeys_exact_token_limit(tmp_path: Path) -> None:
    client = limited_client(save_tokenizer(tmp_path / "tokenizer.json"), 32)
    assert client._prepare_texts(["a a"], role="document") == ["a a"]
    with pytest.raises(EmbeddingInputTooLongError):
        client._prepare_texts([" ".join(["a"] * 33)], role="document")


@pytest.mark.parametrize("text", ["a", "aa", "a a", " ".join(["a"] * 300)])
def test_split_text_matches_full_tokenization(
    text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = limited_client(save_tokenizer(tmp_path / "tokenizer.json"), 32)
    actual = client.split_text(text)
    monkeypatch.setattr(client, "_cannot_reach_token_limit", lambda _: False)
    assert client.split_text(text) == actual
    assert "".join(span.text for span in actual) == text
