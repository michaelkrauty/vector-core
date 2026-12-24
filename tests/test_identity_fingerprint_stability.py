"""Every index stores these digests, so one that changes makes it embed everything again.

The expected values were computed by v1.14.0.
"""

from pathlib import Path
from typing import Any

import pytest

from vector_core.embeddings.client import EmbeddingClient
from vector_core.embeddings.identity import EmbeddingIdentity

TOKENIZER = (
    '{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,'
    '"pre_tokenizer":null,"post_processor":null,"decoder":null,'
    '"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}'
)


@pytest.mark.parametrize(
    ("options", "fingerprint", "document_fingerprint"),
    [
        pytest.param(
            {"profile": "raw"},
            "eb65488f10509c09d6a0d1dd52f4c072677475eb2afb62a1a6dd0c127b39c812",
            "a349de2cbf7558cb095783655cbe4f360eb04273b2e87dcd1ef5f516fa46cb17",
            id="raw",
        ),
        pytest.param(
            {"profile": "qwen3"},
            "364b24e1955b3cc0481b57b30aba84d232b0c6d273d807e00623ff0e0abf9921",
            "a349de2cbf7558cb095783655cbe4f360eb04273b2e87dcd1ef5f516fa46cb17",
            id="qwen3",
        ),
        pytest.param(
            {"profile": "nemotron3", "cache_namespace": "space"},
            "7ea915788167f468df9d65b34a6bb2146919fb7f6c531a9f6f6e576eb020f602",
            "01d701fd8d5db28daed442ab3c0d3cf91b74b1a24dfa3d2e17175fff800a6e7b",
            id="nemotron3",
        ),
        pytest.param(
            {
                "profile": "raw",
                "query_prefix": "query: ",
                "document_prefix": "doc: ",
                "query_request_instruction": "find",
                "document_request_instruction": "store",
            },
            "ecd83d682acbc72c76f92fcb05a109aa1c7a1de96bc3383a9e8a059ccc6640c3",
            "fb8e5725a7b3dd01357548f50845efb2a22ce5f7cf8ed18d56761f48875d194f",
            id="prefixes-and-instructions",
        ),
        pytest.param(
            {
                "profile": "raw",
                "max_input_bytes": 9000,
                "max_text_chars": 8000,
                "query_suffix": "<q>",
                "document_suffix": "<d>",
            },
            "efe53481d82690e465b00c0b63fa818b5dd6e958fe3fb21d51332b47333966b6",
            "65b9bf50ef37156a17309cda7e557df1fbe7f4f94360dbee511d4c278068c0ed",
            id="limits-and-suffixes",
        ),
        pytest.param(
            {
                "profile": "raw",
                "tokenizer_path": "tokenizer.json",
                "max_input_tokens": 512,
                "reserved_tokens": 4,
            },
            "d684c2126fa3bf71cb45fb6df8fef68b6c9796dda26d04d3ca6b1399a33137b9",
            "a26f2424ccf2a226533e004aa1253fdade18f759bc5175eb726b5bd10eb5182e",
            id="tokenizer",
        ),
        pytest.param(
            {
                "profile": "raw",
                "supported_modalities": ("text", "image"),
                "dimensions_param": 3,
                "document_request_instruction": "Represent the input.",
            },
            "31f5c042046a09fc147843bd454091f8ecff72db6264c238ed836fd321e37829",
            "19a02d94388f3dca5ef2e21cf6e22f9175137161a2889466ac4feb98f22dd470",
            id="multimodal",
        ),
    ],
)
def test_client_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, Any],
    fingerprint: str,
    document_fingerprint: str,
) -> None:
    (tmp_path / "tokenizer.json").write_text(TOKENIZER)
    monkeypatch.chdir(tmp_path)
    client = EmbeddingClient(
        base_url="https://example.test", model="model", dim=3, global_concurrency=0, **options
    )
    identity = client.configured_identity()
    assert identity.fingerprint == fingerprint
    assert identity.document_fingerprint == document_fingerprint


def test_token_id_identity() -> None:
    identity = EmbeddingIdentity(
        "model",
        None,
        "https://example.test",
        3,
        input_encoding="token_ids",
        tokenizer_fingerprint="b" * 64,
        tokenizer_implementation="tokenizers",
        tokenizer_version="1.0",
    )
    assert (
        identity.fingerprint == "3f66bb859138b64bf48070b0e448a1f4066fa3660588502ece9c08a6e5eecc36"
    )
    assert (
        identity.document_fingerprint
        == "890153caa8414304c66c314d56638543238c82508f79e8ccb891a85fa69fc91a"
    )
