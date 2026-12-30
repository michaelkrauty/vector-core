"""Shared tokenization utilities for sparse vector generation.

This module centralizes text tokenization and fuzzy token matching used by
both SparseVectorizer and GlobalVocabulary to ensure consistent behavior and
avoid code duplication.
"""

import re
from collections.abc import Callable, Collection, Container, Iterable
from functools import lru_cache

# Compiled regex patterns for tokenization (module-level for performance)
# Matches identifiers, words and numbers: runs of ASCII letters, digits and underscores
IDENTIFIER_PATTERN = re.compile(r"[a-zA-Z0-9_]+")
# Matches the subwords of a run without underscores: an acronym, also before a
# plural "s" or a capitalized word (LLMs, HTTPServer), a word, or a number
CAMEL_CASE_PATTERN = re.compile(
    r"[A-Z]{2,}(?=s(?![a-z]))|[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+"
)

# The same two for release 1.x, whose documents may still be stored (see former_tokens())
_FORMER_IDENTIFIER = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
_FORMER_SUBWORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)")

# Longer names are encoded data; indexing them whole would only grow the vocabulary.
_MAX_COMPOUND_LENGTH = 64
# A name with more separate numbers is a digest or encoded data (a5fecfb3e2d1),
# whose fragments mean nothing on their own.
_MAX_NUMBERS = 3

# Fuzzy matching compares a query token only with candidates whose length is
# within this many characters of its own.
FUZZY_LENGTH_WINDOW = 2
# Words that fuzzy matching may correct. One edit turns a shorter word into another
# word (cron, crown), and a name with a digit or underscore into another name.
_CORRECTABLE = re.compile(r"[^\W\d_]{5,}")
# Words shorter than this match within one edit, longer ones within two.
_TWO_EDIT_LENGTH = 9


def former_tokens(text: str) -> set[str]:
    """Every token that release 1.x may have taken from a text."""
    return {
        part.lower()
        for name in _FORMER_IDENTIFIER.findall(text)
        for part in _FORMER_SUBWORD.findall(name) or name.split("_")
    }


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Compute Levenshtein (edit) distance between two strings.

    Insertions, deletions and substitutions each cost 1; characters are
    compared by code point.

    Args:
        s1: First string
        s2: Second string

    Returns:
        Minimum number of single-character edits to transform s1 into s2
    """
    from rapidfuzz.distance import Levenshtein  # noqa: PLC0415

    return Levenshtein.distance(s1, s2)


def _similarity_from_distance(distance: int, max_len: int) -> float:
    """Similarity for an edit distance between strings whose longer length is max_len."""
    return 1.0 - (distance / max_len)


def levenshtein_similarity(s1: str, s2: str) -> float:
    """
    Compute similarity (0-1) based on Levenshtein distance.

    The similarity is ``1 - distance / max(len(s1), len(s2))``.

    Args:
        s1: First string
        s2: Second string

    Returns:
        Similarity score between 0.0 (completely different) and 1.0 (identical);
        0.0 when either string is empty
    """
    if not s1 or not s2:
        return 0.0
    return _similarity_from_distance(levenshtein_distance(s1, s2), max(len(s1), len(s2)))


def _max_qualifying_distance(max_len: int, threshold: float) -> int:
    """Largest distance whose similarity is positive and at least threshold, or -1.

    Similarity falls as distance grows, so the qualifying distances are exactly
    0 through the returned value. Testing each distance with the same float
    expression the scores use keeps the boundary identical to comparing the
    similarity itself, e.g. distance 2 at length 8 scores exactly 0.75 and
    qualifies for threshold 0.75. Distance max_len scores 0.0, which never
    counts as a match.
    """
    best = -1
    for distance in range(max_len):
        if _similarity_from_distance(distance, max_len) < threshold:
            break
        best = distance
    return best


class FuzzyCandidateIndex:
    """Candidate tokens grouped by length for fuzzy matching of query tokens.

    Build it once from an ordered collection of tokens and reuse it for many
    lookups. The order of the tokens decides ties (see best_match).
    """

    __slots__ = ("_buckets",)

    def __init__(self, tokens: Iterable[str]) -> None:
        """
        Group tokens by length, keeping each token's position in the input.

        Args:
            tokens: Candidate tokens in the order that decides ties. Words under
                five letters and names with digits or underscores are left out,
                as they only ever match exactly.
        """
        buckets: dict[int, tuple[list[str], list[int]]] = {}
        for position, token in enumerate(tokens):
            if _CORRECTABLE.fullmatch(token) is None:
                continue
            bucket = buckets.get(len(token))
            if bucket is None:
                bucket = buckets[len(token)] = ([], [])
            bucket[0].append(token)
            bucket[1].append(position)
        self._buckets = buckets

    def best_match(self, token: str, threshold: float) -> tuple[str | None, float]:
        """
        Find the candidate most similar to token.

        Every candidate whose length is within FUZZY_LENGTH_WINDOW of the
        token's length is scored as ``1 - distance / longer length``, where the
        optimal string alignment distance counts swapping two adjacent
        characters as one edit. |len(a) - len(b)| is a lower bound on that
        distance, so the window only skips tokens that cannot be close matches;
        the candidates inside it are not capped, since any cap could drop the
        closest match. A candidate qualifies when its similarity is above 0.0
        and at least threshold, within one edit if either word is shorter than
        nine letters and within two otherwise. The highest similarity wins, and
        among equal similarities the candidate that came first in the tokens
        the index was built from wins.

        Args:
            token: Token to match. One the index would leave out never matches.
            threshold: Minimum similarity (0-1)

        Returns:
            Tuple of (best_match, similarity) or (None, 0.0) if nothing qualifies
        """
        from rapidfuzz import process  # noqa: PLC0415
        from rapidfuzz.distance import OSA  # noqa: PLC0415

        target_len = len(token)
        best_match: str | None = None
        best_score = 0.0
        best_position = -1
        if _CORRECTABLE.fullmatch(token) is None:
            return best_match, best_score

        for length in range(
            max(0, target_len - FUZZY_LENGTH_WINDOW), target_len + FUZZY_LENGTH_WINDOW + 1
        ):
            bucket = self._buckets.get(length)
            if bucket is None:
                continue
            max_len = max(target_len, length)
            max_distance = min(
                _max_qualifying_distance(max_len, threshold),
                1 if min(target_len, length) < _TWO_EDIT_LENGTH else 2,
            )
            if max_distance < 0:
                continue
            candidates, positions = bucket
            # Every candidate in this bucket shares max_len, so the smallest
            # distance is the highest similarity. extractOne returns the first
            # candidate at the smallest distance not above max_distance.
            found = process.extractOne(
                token,
                candidates,
                scorer=OSA.distance,
                processor=None,
                score_cutoff=max_distance,
            )
            if found is None:
                continue
            candidate, distance, offset = found
            score = _similarity_from_distance(distance, max_len)
            position = positions[offset]
            # Buckets are visited by length, not in token order, so equal
            # scores from different buckets are resolved by position.
            if (
                best_match is None
                or score > best_score
                or (score == best_score and position < best_position)
            ):
                best_match = candidate
                best_score = score
                best_position = position

        return best_match, best_score


# Default stop tokens (common English words with low signal for code/text search)
# fmt: off
DEFAULT_STOP_TOKENS: set[str] = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "shall", "can", "need", "dare",
    "and", "or", "not", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "into", "through", "during", "before", "after",
    "above", "below", "between", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "each",
    "few", "more", "most", "other", "some", "such", "no", "nor", "only",
    "own", "same", "so", "than", "too", "very", "just", "also",
}
# fmt: on


@lru_cache(maxsize=1 << 16)
def _split_identifier(identifier: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The lowercase subwords of one identifier, and the compound names they form.

    ``getUserData_v2`` has the subwords get, user, data, v and 2, and the
    compounds getuserdata, v2 and getuserdata_v2.
    """
    words: list[str] = []
    compounds: list[str] = []
    parts = [part for part in identifier.split("_") if part]
    for part in parts:
        subwords = CAMEL_CASE_PATTERN.findall(part)
        if len(subwords) == 1:
            words.append(part)
            continue
        compounds.append(part)
        if sum(map(str.isdigit, subwords)) <= _MAX_NUMBERS:
            words.extend(subwords)
    if len(parts) > 1:
        compounds.append(identifier.strip("_"))
    return (
        tuple(word.lower() for word in words),
        tuple(name.lower() for name in compounds if len(name) <= _MAX_COMPOUND_LENGTH),
    )


def default_tokenize(
    text: str,
    min_token_length: int = 2,
    stop_tokens: set[str] | None = None,
    custom_tokenizer: Callable[[str], list[str]] | None = None,
) -> list[str]:
    """
    Tokenize text for sparse vectorization.

    Handles:
    - camelCase splitting (getUserData -> get, user, data, getuserdata)
    - snake_case splitting (MAX_RETRIES -> max, retries, max_retries)
    - Acronyms and numbers (LLMs -> llm, llms; RTX3090 -> rtx, 3090, rtx3090)
    - Stop word filtering
    - Minimum length filtering

    A name that splits also yields itself, so a document with the exact name
    scores for it on top of its subwords. Two kinds of names yield less: one of
    more than 64 characters only its subwords, and one with more than three
    separate numbers, such as a digest, only itself.

    Args:
        text: Text to tokenize
        min_token_length: Minimum token length to include (default 2)
        stop_tokens: Set of stop tokens to filter. Default: DEFAULT_STOP_TOKENS
        custom_tokenizer: Optional custom tokenizer function to use instead

    Returns:
        List of normalized lowercase tokens
    """
    if custom_tokenizer:
        return custom_tokenizer(text)

    if stop_tokens is None:
        stop_tokens = DEFAULT_STOP_TOKENS

    return [
        token
        for identifier in IDENTIFIER_PATTERN.findall(text)
        for group in _split_identifier(identifier)
        for token in group
        if len(token) >= min_token_length and token not in stop_tokens
    ]


def correctable_tokens(query: str, tokens: Collection[str], known: Container[str]) -> set[str]:
    """The tokens of a tokenized query that may be misspellings of known ones.

    An unknown compound whose subwords are all known is a name that does not
    occur, not a misspelling: matching ``maxRetries`` to ``maxEntries`` would
    outrank documents about retries.
    """
    unknown = {token for token in tokens if token not in known and _CORRECTABLE.fullmatch(token)}
    if unknown:
        present = set(tokens)
        for words, compounds in map(_split_identifier, IDENTIFIER_PATTERN.findall(query)):
            indexed = [word for word in words if word in present]
            if indexed and all(word in known for word in indexed):
                unknown.difference_update(compounds)
    return unknown
