import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGES = [
    "vector_core",
    *(f"vector_core.{name}" for name in ("embeddings", "storage", "facts", "glossary", "indexing")),
]


@pytest.mark.parametrize("name", PACKAGES)
def test_exports_match_type_checking_and_origins(name: str) -> None:
    package = importlib.import_module(name)
    tree = ast.parse(Path(package.__file__).read_text())
    call = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "lazy_exports"
    )
    exports = ast.literal_eval(call.args[1])
    origins = {item: module for module, items in exports.items() for item in items}
    eager = {"__version__"} if name == "vector_core" else set()
    type_checking = next(
        node
        for node in tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
    )
    typed = {
        alias.asname or alias.name
        for node in type_checking.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert set(package.__all__) == set(origins) | eager
    assert typed == set(origins)
    assert set(package.__all__) <= set(dir(package))
    for symbol, module in origins.items():
        assert getattr(package, symbol) is getattr(importlib.import_module(module), symbol)
    with pytest.raises(AttributeError):
        _ = package.no_such_export_xyz
    namespace: dict[str, object] = {}
    exec(f"from {name} import *", namespace)
    assert set(package.__all__) <= namespace.keys()


BACKENDS = {
    *("pydantic", "pydantic_settings", "qdrant_client", "httpx", "numpy", "rapidfuzz"),
    *("tokenizers", "PIL", "mcp", "pathspec"),
}


@pytest.mark.parametrize(
    "module", ["vector_core", "vector_core.cli_utils", "vector_core.errors", "vector_core.mcp"]
)
def test_light_modules_load_only_the_standard_library(module: str) -> None:
    code = f"import sys, {module}; assert not set(sys.modules) & {BACKENDS!r}"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "statement",
    [
        "import vector_core.settings",
        "from vector_core.settings import settings",
        "from vector_core import settings",
        "import vector_core.embeddings.client",
    ],
)
def test_settings_are_the_object_and_not_the_submodule(statement: str) -> None:
    code = (
        f"{statement}\nimport vector_core, vector_core.settings\n"
        "from vector_core import settings as exported, VectorCoreSettings\n"
        "from vector_core.settings import settings as defined\n"
        "assert vector_core.settings is exported is defined\n"
        "assert isinstance(exported, VectorCoreSettings)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_submodules_are_reachable_without_explicit_import() -> None:
    code = (
        "import vector_core; assert vector_core.embeddings.__name__ == 'vector_core.embeddings'; "
        "assert vector_core.storage.qdrant.__name__ == 'vector_core.storage.qdrant'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    ("arguments", "expected_status"),
    [
        (["--help"], 0),
        (["--version"], 0),
        (["migrate", "--help"], 0),
        (["unknown-command"], 2),
        (["--ver"], 2),
    ],
)
def test_cli_early_exits_do_not_load_backends(arguments: list[str], expected_status: int) -> None:
    code = f"""
import sys
from vector_core.cli import main
sys.argv = ['vector-core-embed', *{arguments!r}]
try:
    status = main()
except SystemExit as error:
    status = error.code
assert status == {expected_status!r}
assert not set(sys.modules) & {BACKENDS!r}
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


def test_search_imports_no_sdk_or_inference_runtime() -> None:
    code = """
import sys
from vector_core import QdrantStorage, HybridSearcher, EmbeddingClient
from vector_core.storage import embedding_migration
assert not {"qdrant_client", "grpc", "numpy", "rapidfuzz"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)
