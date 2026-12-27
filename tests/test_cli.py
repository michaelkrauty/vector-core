"""Tests for the vector-core-embed command, with no real backend or user files."""

import json
import os
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vector_core import __version__, cli, embeddings, storage
from vector_core.embeddings.cache import EmbeddingCache
from vector_core.embeddings.identity import EmbeddingIdentity
from vector_core.errors import EmbeddingUnavailableError
from vector_core.storage import embedding_migration
from vector_core.storage.embedding_migration import (
    EmbeddingMigrationError,
    GenerationInfo,
    MigrationPlan,
    MigrationProgress,
    MigrationResult,
    _EmbedderRequiredError,
    _MissingAliasError,
)
from vector_core.storage.qdrant import QdrantConnectionError

OLD = EmbeddingIdentity("old-model", None, "http://old.test", 4)
NEW = EmbeddingIdentity("new-model", None, "http://new.test", 8)
SECRET = "sk-very-secret"
CONFIG = f"""\
active = "a"

[servers]
notes = "b"

[profiles.a]
url = "http://user:{SECRET}@a.test"
model = "model-a"
dim = 4
api_key = "{SECRET}"

[profiles.b]
model = "model-b"
dim = 8
embedding_api_key = "{SECRET}"
"""


class Harness:
    """Fake storage, clients and migration functions, recording their use."""

    def __init__(self) -> None:
        self.storages: list[Any] = []
        self.embedders: list[Any] = []
        self.calls: dict[str, dict[str, Any]] = {}
        self.plan: dict[str, Any] = {}
        self.error: BaseException | None = None

    def storage(self, **kwargs: Any) -> Any:
        return self._resource(self.storages, kwargs)

    def embedder(self, config: Any) -> Any:
        return self._resource(
            self.embedders, {"model": config.embedding_model, "dim": config.embedding_dim}
        )

    @staticmethod
    def _resource(made: list[Any], kwargs: dict[str, Any]) -> Any:
        resource = SimpleNamespace(**kwargs, closed=False)

        async def close() -> None:
            resource.closed = True

        resource.close = close
        made.append(resource)
        return resource

    async def run_plan(self, _storage: Any, name: str, _embedder: Any, **kwargs: Any) -> Any:
        self.calls["plan"] = kwargs
        values: dict[str, Any] = {
            "logical_name": name,
            "source_collection": "src",
            "source_identity": OLD,
            "target_identity": NEW,
            "needs_migration": True,
            "total_sources": 10,
            "total_chars": 100,
            "missing_sources": 0,
            "resumable_collection": None,
            "resumable_sources": 0,
            "reverts_superseded": False,
            "model_info": {"model": "new-model", "model_available": True},
        }
        return MigrationPlan(**{**values, **self.plan})

    async def run_migrate(self, _storage: Any, name: str, _embedder: Any, **kwargs: Any) -> Any:
        self.calls["migrate"] = kwargs
        if kwargs["progress_callback"]:
            kwargs["progress_callback"](MigrationProgress(name, "dst", "build", 5, 10))
        if self.error:
            raise self.error
        state = "built" if kwargs["build_only"] else "published"
        return MigrationResult(name, "src", "dst", NEW, state, 2, embedded_sources=10)

    async def run_rollback(self, _storage: Any, name: str, **kwargs: Any) -> Any:
        self.calls["rollback"] = kwargs
        if self.error:
            raise self.error
        return MigrationResult(name, "dst", "src", OLD, "published", 3)

    async def run_list(self, _storage: Any, name: str | None = None) -> list[GenerationInfo]:
        self.calls["list"] = {"name": name}
        common = ("docs", "ready", True, NEW, 11, 2, "src", "src", 10, 10, "2026-01-01")
        return [
            GenerationInfo("vcgen_1", *common),
            GenerationInfo("vcgen_2", "docs", "unknown", False, None, 1, 0, None, None, 0, 0, None),
        ]

    async def run_prune(self, storage: Any, name: str | None, **kwargs: Any) -> Any:
        self.calls["prune"] = {"name": name, **kwargs}
        return (await self.run_list(storage, name))[1:]


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> Harness:
    for key in list(os.environ):
        if key.upper().startswith("VECTOR_EMBEDDING_") and key != "VECTOR_EMBEDDING_CONFIG":
            monkeypatch.delenv(key)
    fake = Harness()
    monkeypatch.setattr(storage, "QdrantStorage", fake.storage)
    monkeypatch.setattr(
        embeddings, "EmbeddingClient", SimpleNamespace(from_settings=fake.embedder)
    )
    monkeypatch.setattr(storage, "plan_embedding_migration", fake.run_plan)
    monkeypatch.setattr(storage, "run_embedding_migration", fake.run_migrate)
    monkeypatch.setattr(storage, "rollback_embedding_migration", fake.run_rollback)
    monkeypatch.setattr(storage, "list_embedding_generations", fake.run_list)
    monkeypatch.setattr(storage, "prune_embedding_generations", fake.run_prune)
    return fake


@pytest.fixture
def config(tmp_path: Path) -> Path:
    path = tmp_path / "embedding.toml"
    path.write_text(CONFIG)
    return path


@pytest.fixture(autouse=True)
def _resources_closed(harness: Harness) -> Any:
    yield
    assert all(resource.closed for resource in harness.storages + harness.embedders)


Capture = pytest.CaptureFixture[str]


def run(capsys: Capture, *argv: object, code: int = 0) -> tuple[str, str]:
    assert cli.main([str(arg) for arg in argv]) == code
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err
    return captured.out, captured.err


def run_json(capsys: Capture, *argv: object) -> Any:
    return json.loads(run(capsys, *argv, "--json")[0])


def test_profile_list(config: Path, capsys: Capture) -> None:
    data = run_json(capsys, "profile", "list", "--config", config)
    assert data["active"] == "a"
    assert data["servers"] == {"notes": "b"}
    assert data["profiles"]["a"]["api_key"] == data["profiles"]["b"]["api_key"] == "<set>"
    assert data["profiles"]["a"]["url"] == "http://<redacted>@a.test"
    out, _ = run(capsys, "profile", "list", "--config", config)
    assert "* a: model=model-a dim=4" in out
    assert "server notes: b" in out
    assert os.environ["VECTOR_EMBEDDING_CONFIG"] == ""


def test_profile_list_without_config(capsys: Capture) -> None:
    assert "disabled" in run(capsys, "profile", "list")[0]


@pytest.mark.parametrize(
    ("argv", "model"), [((), "model-a"), (("b",), "model-b"), (("--service", "notes"), "model-b")]
)
def test_profile_show(config: Path, capsys: Capture, argv: tuple[str, ...], model: str) -> None:
    data = run_json(capsys, "profile", "show", *argv, "--config", config)
    assert data["settings"]["embedding_model"] == model
    assert data["settings"]["embedding_api_key"] == "<set>"
    out, _ = run(capsys, "profile", "show", *argv, "--config", config)
    assert f"embedding_model: '{model}'" in out


def test_profile_show_warns_about_environment(
    config: Path, capsys: Capture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VECTOR_EMBEDDING_DIM", "9")
    assert "VECTOR_EMBEDDING_DIM" in run(capsys, "profile", "show", "--config", config)[1]
    monkeypatch.setenv("VECTOR_EMBEDDING_MODEL", "other")
    assert "not used" in run(capsys, "profile", "show", "--config", config)[1]


def test_explicit_profile_outranks_environment(
    harness: Harness, config: Path, capsys: Capture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VECTOR_EMBEDDING_DIM", "9")
    monkeypatch.setenv("VECTOR_EMBEDDING_MODEL", "other")
    out, err = run(capsys, "profile", "show", "b", "--config", config, "--json")
    values = json.loads(out)["settings"]
    assert (values["embedding_model"], values["embedding_dim"]) == ("model-b", 8)
    assert err == ""
    run(capsys, "plan", "docs", "--profile", "b", "--config", config)
    assert harness.embedders[0].model == "model-b"


def test_profile_list_reports_an_unusable_profile(config: Path, capsys: Capture) -> None:
    config.write_text(CONFIG + "from_the_future = 1\n")
    data = run_json(capsys, "profile", "list", "--config", config)
    assert "from_the_future" in data["profiles"]["b"]["error"]
    assert data["profiles"]["a"]["model"] == "model-a"


def test_profile_errors(config: Path, tmp_path: Path, capsys: Capture) -> None:
    _, err = run(capsys, "profile", "show", "zzz", "--config", config, code=2)
    assert "Unknown embedding profile" in err
    assert "unknown" in run(capsys, "profile", "show", "a", code=2)[1]
    missing = tmp_path / "missing.toml"
    assert "does not exist" in run(capsys, "profile", "list", "--config", missing, code=2)[1]


def test_invalid_settings_do_not_leak_values(config: Path, capsys: Capture) -> None:
    config.write_text(CONFIG.replace("dim = 4", f'dim = "{SECRET}"'))
    for command in ("show", "use"):
        out, _ = run(capsys, "profile", command, "a", "--config", config, "--json", code=2)
        error = json.loads(out)["error"]
        assert error["code"] == "config_error"
        assert "embedding_dim" in error["message"]


def test_profile_use_and_unset(config: Path, capsys: Capture) -> None:
    out, err = run(capsys, "profile", "use", "b", "--config", config)
    assert "'b'" in out
    assert "restart" in err
    data = run_json(capsys, "profile", "use", "a", "--service", "docs", "--config", config)
    assert data["service"] == "docs"
    parsed = tomllib.loads(config.read_text())
    assert parsed["active"] == "b"
    assert parsed["servers"] == {"notes": "b", "docs": "a"}
    run(capsys, "profile", "unset-server", "notes", "--config", config)
    run_json(capsys, "profile", "unset-server", "docs", "--config", config)
    assert tomllib.loads(config.read_text())["servers"] == {}
    run(capsys, "profile", "use", "zzz", "--config", config, code=2)


def test_status(harness: Harness, config: Path, capsys: Capture) -> None:
    argv = ("status", "docs", "--config", config, "--qdrant-url", "http://q", "--qdrant-api-key")
    data = run_json(capsys, *argv, "key")
    assert data["active_profile"] == "a"
    assert data["generations"][0]["model"] == "new-model"
    assert data["generations"][0]["document_fingerprint"] == NEW.document_fingerprint[:12]
    assert data["generations"][1]["model"] is None
    assert (harness.storages[0].url, harness.storages[0].api_key) == ("http://q", "key")
    assert harness.calls["list"]["name"] == "docs"
    assert "* docs vcgen_1 state=ready epoch=2" in run(capsys, "status")[0]


def test_plan(harness: Harness, config: Path, capsys: Capture) -> None:
    data = run_json(capsys, "plan", "docs", "--profile", "b", "--config", config)
    assert data["target_identity"]["model"] == "new-model"
    assert harness.embedders[0].model == "model-b"
    assert harness.calls["plan"]["preflight_check"] is True
    harness.plan = {"reverts_superseded": True, "missing_sources": 3}
    out, err = run(capsys, "plan", "docs", "--no-preflight", "--config", config)
    assert "needs migration: yes" in out
    assert "WARNING" in err
    assert "3 sources" in err
    assert harness.calls["plan"]["preflight_check"] is False


@pytest.mark.parametrize("command", ["plan", "migrate"])
def test_missing_collection_is_an_input_error(
    harness: Harness, capsys: Capture, command: str
) -> None:
    harness.plan = {"source_collection": None}
    out, _ = run(capsys, command, "nowhere", "--json", code=2)
    assert json.loads(out)["error"] == {
        "code": "invalid_input",
        "message": "no collection named 'nowhere'",
    }
    assert "migrate" not in harness.calls


def test_migrate_finishes_an_interrupted_first_publication(
    harness: Harness, capsys: Capture, monkeypatch: pytest.MonkeyPatch
) -> None:
    finished = []

    async def plan(*args: Any, **kwargs: Any) -> Any:
        if not finished:
            raise _MissingAliasError("alias is missing")
        return await harness.run_plan(*args, **kwargs)

    async def finish(_storage: Any, name: str, _resolver: Any) -> None:
        finished.append(name)

    monkeypatch.setattr(storage, "plan_embedding_migration", plan)
    monkeypatch.setattr(embedding_migration, "_finish_first_publication", finish)
    assert "alias is missing" in run(capsys, "plan", "docs", code=1)[1]
    assert finished == []
    assert run_json(capsys, "migrate", "docs")["state"] == "published"
    assert finished == ["docs"]


def test_plan_without_preflight_needs_a_dimension(harness: Harness, capsys: Capture) -> None:
    out, _ = run(capsys, "plan", "docs", "--no-preflight", "--json", code=2)
    error = json.loads(out)["error"]
    assert error["code"] == "invalid_input"
    assert "dimension" in error["message"]
    assert "plan" not in harness.calls


def test_migrate(harness: Harness, config: Path, capsys: Capture) -> None:
    argv = ("migrate", "docs", "--service", "notes", "--config", config)
    data = run_json(capsys, *argv)
    assert data["state"] == "published"
    assert harness.embedders[0].model == "model-b"
    out, err = run(capsys, *argv, "--no-resume", "--build-only", "--batch-points", 3)
    assert "built dst" in out
    assert "[build] 5/10 (50.0%)" in err
    assert "[build]" not in out
    call = harness.calls["migrate"]
    assert (call["resume"], call["build_only"], call["copy_batch_points"]) == (False, True, 3)


def test_migrate_superseded_guard(harness: Harness, capsys: Capture) -> None:
    harness.plan = {"reverts_superseded": True}
    out, err = run(capsys, "migrate", "docs", "--json", code=2)
    assert json.loads(out)["error"]["code"] == "invalid_input"
    assert "rollback" in err
    assert "--allow-rollback" in err
    assert "migrate" not in harness.calls
    run(capsys, "migrate", "docs", "--allow-rollback")
    assert "migrate" in harness.calls


def test_migrate_failures(harness: Harness, capsys: Capture) -> None:
    harness.error = EmbeddingMigrationError("boom")
    assert "Error: boom" in run(capsys, "migrate", "docs", code=1)[1]
    out, _ = run(capsys, "migrate", "docs", "--json", code=1)
    assert json.loads(out) == {"error": {"code": "migration_failed", "message": "boom"}}
    harness.error = KeyboardInterrupt()
    assert "resume" in run(capsys, "migrate", "docs", code=130)[1]


def test_rollback(harness: Harness, config: Path, capsys: Capture) -> None:
    data = run_json(capsys, "rollback", "docs", "--target", "src")
    assert data["target_collection"] == "src"
    assert harness.calls["rollback"] == {"target_collection": "src", "embedder": None}
    out, _ = run(capsys, "rollback", "docs", "--profile", "a", "--config", config)
    assert "published src" in out
    assert harness.calls["rollback"]["embedder"].model == "model-a"


def test_rollback_passes_on_the_target_it_checked(harness: Harness, capsys: Capture) -> None:
    run(capsys, "rollback", "docs")
    assert harness.calls["rollback"]["target_collection"] == "src"


# vcgen_2 replaced vcgen_1, which a rollback made active again, maybe after another migration.
@pytest.mark.parametrize("replaced_source", ["vcgen_1", "vcgen_3"])
def test_repeated_rollback_needs_a_target(
    harness: Harness, capsys: Capture, monkeypatch: pytest.MonkeyPatch, replaced_source: str
) -> None:
    async def rolled_back(_storage: Any, _name: str | None = None) -> list[GenerationInfo]:
        return [
            GenerationInfo(
                "vcgen_1", "docs", "ready", True, OLD, 9, 3, "docs", "vcgen_2", 0, 0, None
            ),
            GenerationInfo(
                *("vcgen_2", "docs", "ready", False, NEW, 9, 2),
                *(replaced_source, replaced_source, 0, 0, None),
            ),
        ]

    monkeypatch.setattr(storage, "list_embedding_generations", rolled_back)
    out, _ = run(capsys, "rollback", "docs", "--json", code=2)
    error = json.loads(out)["error"]
    assert error["code"] == "invalid_input"
    assert "--target vcgen_2" in error["message"]
    assert "rollback" not in harness.calls
    run(capsys, "rollback", "docs", "--target", "vcgen_2")
    assert harness.calls["rollback"]["target_collection"] == "vcgen_2"


def test_rollback_needs_embedder(harness: Harness, capsys: Capture) -> None:
    harness.error = EmbeddingMigrationError("incomplete")
    harness.error.__cause__ = _EmbedderRequiredError("needed")
    assert "--profile" in run(capsys, "rollback", "docs", code=2)[1]
    harness.error = EmbeddingMigrationError("other")
    assert "Error: other" in run(capsys, "rollback", "docs", code=1)[1]


def test_prune(harness: Harness, capsys: Capture) -> None:
    out, err = run(capsys, "prune")
    assert "would delete: docs vcgen_2" in out
    assert "--apply" in err
    assert harness.calls["prune"] == {
        "name": None,
        "keep_retained": 1,
        "include_building": False,
        "dry_run": True,
    }
    argv = ("prune", "docs", "--keep", 0, "--include-building", "--apply")
    data = run_json(capsys, *argv)
    assert data["applied"] is True
    assert harness.calls["prune"] == {
        "name": "docs",
        "keep_retained": 0,
        "include_building": True,
        "dry_run": False,
    }
    assert "deleted: docs vcgen_2" in run(capsys, *argv)[0]


def test_cache(tmp_path: Path, capsys: Capture) -> None:
    where = ("--cache-dir", tmp_path)
    assert run_json(capsys, "cache", "stats", *where)["entries"] == 0
    assert list(tmp_path.iterdir()) == []

    cache = EmbeddingCache(tmp_path / "embeddings.db")
    cache.set_many({"1": [1.0], "2": [2.0]}, expected_dim=1, namespace="x")
    cache.set_many({"3": [3.0]}, expected_dim=1, namespace="y")
    cache.set_many({"4": [4.0]}, expected_dim=1)
    cache.close()
    vocabulary = tmp_path / "global_vocabulary.db"
    vocabulary.write_bytes(b"keep")

    out, _ = run(capsys, "cache", "stats", *where)
    assert "4 entries" in out
    assert "x dim=1: 2" in out
    out, err = run(capsys, "cache", "purge", "--namespace", "x", *where)
    assert "would delete 2" in out
    assert "--apply" in err
    assert run_json(capsys, "cache", "purge", "--all", *where)["entries"] == 4
    assert run_json(capsys, "cache", "stats", *where)["entries"] == 4

    purged = run_json(capsys, "cache", "purge", "--namespace", "x", "--apply", *where)
    assert (purged["applied"], purged["entries"]) == (True, 2)
    assert run_json(capsys, "cache", "purge", "--namespace", "", "--apply", *where)["entries"] == 1
    assert "deleted 1 " in run(capsys, "cache", "purge", "--all", "--apply", *where)[0]
    assert run_json(capsys, "cache", "stats", *where)["entries"] == 0
    assert vocabulary.read_bytes() == b"keep"


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["profile"],
        ["cache", "purge"],
        ["cache", "purge", "--all", "--namespace", "x"],
        ["prune", "--keep", "-1"],
        ["migrate", "docs", "--batch-points", "0"],
        ["prune", "x", "--app"],
        ["cache", "purge", "--all", "--app"],
        ["media", "gc", "--app"],
        ["prune", "--include"],
        ["--js", "status"],
    ],
)
def test_usage_errors(argv: list[str], harness: Harness, capsys: Capture) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main(argv)
    assert error.value.code == 2
    assert harness.calls == {}
    capsys.readouterr()
    with pytest.raises(SystemExit) as error:
        cli.main(["--json", *argv])
    assert error.value.code == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_input"


def test_version(capsys: Capture) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main(["--version"])
    assert error.value.code == 0
    assert capsys.readouterr().out == f"vector-core-embed {__version__}\n"


@pytest.mark.parametrize(
    "argv",
    [
        ["--json", "profile", "list"],
        ["profile", "--json", "list"],
        ["profile", "list", "--json"],
    ],
)
def test_json_is_accepted_anywhere(argv: list[str], config: Path, capsys: Capture) -> None:
    out, _ = run(capsys, *argv, "--config", config)
    assert json.loads(out)["active"] == "a"


def test_quiet_keeps_results_warnings_and_errors(harness: Harness, capsys: Capture) -> None:
    harness.plan = {"missing_sources": 3}
    for argv in (("-q", "migrate", "docs"), ("migrate", "docs", "--quiet")):
        out, err = run(capsys, *argv)
        assert "published dst" in out
        assert err.count("\n") == 1
        assert "3 sources have no recoverable text" in err
        assert harness.calls["migrate"]["progress_callback"] is None
    assert run(capsys, "-q", "prune")[1] == ""


def test_plan_warns_about_what_would_block_publishing(harness: Harness, capsys: Capture) -> None:
    harness.plan = {"missing_sources": 3, "invalid_lineage_sources": 2, "orphaned_fragments": 1}
    out, err = run(capsys, "plan", "docs")
    assert "3 missing text, 2 with invalid lineage" in out
    assert "3 sources have no recoverable text" in err
    assert "2 sources and 1 derived fragments have invalid lineage" in err


def test_migrating_an_unknown_collection_is_a_usage_error(
    harness: Harness, capsys: Capture
) -> None:
    harness.plan = {"source_collection": None}
    assert "no collection named 'docs'" in run(capsys, "migrate", "docs", code=2)[1]
    assert "migrate" not in harness.calls


def test_failures_name_their_cause_in_json(harness: Harness, capsys: Capture) -> None:
    for error, code in (
        (EmbeddingUnavailableError("http://e", 0.0, "down"), "embedding_service_error"),
        (QdrantConnectionError("down"), "qdrant_error"),
        (RuntimeError("down"), "internal_error"),
    ):
        harness.error = error
        out, err = run(capsys, "rollback", "docs", "--json", code=1)
        assert json.loads(out) == {"error": {"code": code, "message": "down"}}
        assert err == ""


INVALID_ENVIRONMENT = {
    "VECTOR_DENSE_WEIGHT": "0",
    "VECTOR_SPARSE_WEIGHT": "0",
    "VECTOR_EMBEDDING_API_KEY": SECRET,
}


def run_process(*argv: str) -> subprocess.CompletedProcess[str]:
    """Run the command in a new process, whose environment holds invalid settings."""
    result = subprocess.run(
        [sys.executable, "-m", "vector_core.cli", *argv],
        env={**os.environ, **INVALID_ENVIRONMENT},
        capture_output=True,
        text=True,
        check=False,
    )
    assert SECRET not in result.stdout + result.stderr
    return result


@pytest.mark.parametrize("argv", [["--json", "--version"], ["--help"], ["profile", "list"]])
def test_invalid_environment_does_not_affect_commands_without_settings(argv: list[str]) -> None:
    result = run_process(*argv)
    assert (result.returncode, result.stderr) == (0, "")


def test_local_commands_do_not_import_network_clients() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from vector_core.cli import main\n"
            "import sys\n"
            "assert main(['profile', 'list']) == 0\n"
            "assert main(['cache', 'stats']) == 0\n"
            "assert not {'qdrant_client', 'httpx'} & sys.modules.keys()\n",
        ],
        check=True,
    )


@pytest.mark.parametrize("argv", [["status"], ["cache", "stats"], ["profile", "show"]])
def test_invalid_environment_is_a_config_error(argv: list[str]) -> None:
    problem = "At least one of dense_weight or sparse_weight must be > 0"
    result = run_process(*argv)
    assert (result.returncode, result.stdout) == (2, "")
    assert problem in result.stderr
    assert "Traceback" not in result.stderr

    result = run_process("--json", *argv)
    assert (result.returncode, result.stderr) == (2, "")
    error = json.loads(result.stdout)["error"]
    assert error["code"] == "config_error"
    assert problem in error["message"]


@pytest.mark.parametrize("output", [[], ["--json"]])
@pytest.mark.parametrize(
    "argv",
    [
        ["--qdrant-api-key", SECRET, "status"],
        ["profile", "list", "--qdrant-api-key", SECRET],
        ["profile", "list", f"--qdrant-api-key={SECRET}"],
        ["--qdrant-url", f"http://user:{SECRET}@q.test", "status"],
        ["--qdrant-api-key", f"{SECRET}\\\n", "status"],  # Quoted with escapes
    ],
)
def test_misplaced_credentials_are_not_quoted(
    argv: list[str], output: list[str], capsys: Capture
) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main([*output, *argv])
    captured = capsys.readouterr()
    assert stop.value.code == 2
    assert "<redacted>" in captured.out + captured.err
    assert SECRET not in captured.out + captured.err


@pytest.mark.parametrize(
    ("environment", "problem"),
    [
        ({"VECTOR_EMBEDDING_CONFIG": "."}, "Is a directory"),
        ({"VECTOR_EMBEDDING_TOKENIZER_PATH": "."}, "Is a directory"),
        (
            {
                "VECTOR_EMBEDDING_TOKENIZER_PATH": "broken.json",
                "VECTOR_EMBEDDING_INPUT_ENCODING": "token_ids",
            },
            "tokenizer file is unusable",
        ),
    ],
)
def test_unusable_file_is_a_config_error(
    environment: dict[str, str], problem: str, tmp_path: Path
) -> None:
    (tmp_path / "broken.json").write_text("{")
    result = subprocess.run(
        [sys.executable, "-m", "vector_core.cli", "plan", "corpus", "--json"],
        env={**os.environ, **environment},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    error = json.loads(result.stdout)["error"]
    assert error["code"] == "config_error"
    assert problem in error["message"]


@pytest.mark.parametrize("ambient", [False, True])
def test_wrong_active_profile_does_not_matter_if_another_is_selected(
    ambient: bool, tmp_path: Path
) -> None:
    config = tmp_path / "embedding.toml"
    config.write_text(
        'active = "wrong"\n[profiles.wrong]\nmodel = "m"\ndim = "none"\n'
        '[profiles.right]\nmodel = "m"\ndim = 768\n'
    )
    environment = {**os.environ, **({"VECTOR_EMBEDDING_CONFIG": str(config)} if ambient else {})}
    argv = ["plan", "corpus", "--no-preflight", *([] if ambient else ["--config", str(config)])]
    argv += ["--qdrant-url", "http://127.0.0.1:1", "--json", "--profile"]
    for profile, code in {"right": "qdrant_error", "wrong": "config_error"}.items():
        result = subprocess.run(
            [sys.executable, "-m", "vector_core.cli", *argv, profile],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        assert json.loads(result.stdout)["error"]["code"] == code


def test_output_cannot_control_the_terminal(config: Path, capsys: Capture) -> None:
    config.write_text(CONFIG.replace("model-a", "model\\u001b[31m-a"))
    out, _ = run(capsys, "profile", "list", "--config", config)
    assert "model=model-a" in out


@pytest.mark.parametrize("argv", [["--help"], ["profile", "list"]])
def test_closed_stdout_ends_quietly(argv: list[str]) -> None:
    command = f"{shlex.join([sys.executable, '-m', 'vector_core.cli', *argv])} | true"
    script = f"set -o pipefail; {command}"
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
    assert (result.returncode, result.stderr) == (0, "")
