import pytest

from vector_core.embeddings.sparse import SparseVectorizer
from vector_core.embeddings.tokenization import (
    FuzzyCandidateIndex,
    default_tokenize,
    former_tokens,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("MAX_RETRIES", {"max", "retries", "max_retries"}),
        ("RTX3090", {"rtx", "3090", "rtx3090"}),
        ("LLMs", {"llm", "llms"}),
        ("HTTPServer", {"http", "server", "httpserver"}),
        ("getUserData_v2", {"get", "user", "data", "getuserdata", "v2", "getuserdata_v2"}),
        ("k8s v2 http2 __init__", {"k8s", "v2", "http", "http2", "init"}),
    ],
)
def test_identifier_tokens(name: str, expected: set[str]) -> None:
    assert set(default_tokenize(name)) == expected


def test_former_tokens_are_those_of_release_1() -> None:
    """The expected values are what 1.14.0 took from each name, short ones and numbers included."""
    expected = {
        "getUser_data": {"get", "user", "data"},
        "RTX3090": {"rt"},
        "LLMs": {"ll", "ms"},
        "MAX_RETRIES": {"ma", "retries"},
        "HTTPServer": {"http", "server"},
        "k8s": {"k", "s"},
        "ID 42": {"id"},
        "_1_2": {"", "1", "2"},
    }
    assert {name: former_tokens(name) for name in expected} == expected


def test_long_compound_and_digest() -> None:
    name = "alpha" * 13 + "Beta"
    assert set(default_tokenize(name)) == {"alpha" * 13, "beta"}
    assert default_tokenize("a5fecfb3e2d1") == ["a5fecfb3e2d1"]


def test_filters_apply_to_subwords_and_compounds() -> None:
    assert default_tokenize("TheCache_v2", min_token_length=3, stop_tokens={"the", "thecache"}) == [
        "cache",
        "thecache_v2",
    ]


def test_custom_tokenizer_replaces_default() -> None:
    assert default_tokenize("The", custom_tokenizer=lambda _: ["X", "the"]) == ["X", "the"]


def test_exact_name_outranks_subwords() -> None:
    vectorizer = SparseVectorizer()
    vectorizer.fit(["maxRetries", "max retries"])
    query = vectorizer.vectorize_query("maxRetries", fuzzy=False)

    def score(text: str) -> float:
        doc = vectorizer.vectorize(text)
        return sum(
            dict(zip(doc.indices, doc.values, strict=True)).get(i, 0) * v
            for i, v in zip(query.indices, query.values, strict=True)
        )

    assert score("maxRetries") > score("max retries")


@pytest.mark.parametrize(("query", "candidate"), [("cahce", "cache"), ("recieve", "receive")])
def test_transposition_matches(query: str, candidate: str) -> None:
    assert FuzzyCandidateIndex([candidate]).best_match(query, 0.7)[0] == candidate


@pytest.mark.parametrize(
    ("query", "candidate"),
    [
        ("cron", "crown"),
        ("crown", "cron"),
        ("cache2", "cache"),
        ("cache", "cache2"),
        ("cache_x", "cachex"),
        ("cachex", "cache_x"),
        ("abcdefg", "abcxyfg"),
        ("abcdefgh", "abcxyfghi"),
    ],
)
def test_ineligible_fuzzy_matches(query: str, candidate: str) -> None:
    assert FuzzyCandidateIndex([candidate]).best_match(query, 0.0)[0] is None


def test_two_edits_allowed_for_long_words() -> None:
    assert FuzzyCandidateIndex(["abcdefghij"]).best_match("abcxyfghij", 0.0)[0] == "abcdefghij"


def test_compound_correction_requires_unknown_subword() -> None:
    vectorizer = SparseVectorizer()
    vectorizer.fit(["max retries", "maxentries", "connectionpool"])
    assert (
        vectorizer.vectorize_query("maxRetries").indices
        == vectorizer.vectorize_query("max retries").indices
    )
    assert (
        vectorizer.vectorize_query("conectionPool").indices
        == vectorizer.vectorize_query("connectionpool").indices
    )
