"""Embedding profile file, selection, and settings integration."""

import fcntl
import os
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import ClassVar

import pytest
from pydantic_settings import SettingsConfigDict

from vector_core.config import (
    clear_server_override,
    get_embedding_config_path,
    load_embedding_config,
    profile_to_settings_kwargs,
    resolve_profile_name,
    set_active_profile,
)
from vector_core.settings import VectorCoreSettings, VectorCoreSettingsMixin

CONFIG = """\
# Keep this comment.
active = "small"  # selection

[servers]
docs = "large"

[profiles.small]
model = "small-model"
dim = 384
tokenizer_path = "~/small.json"
api_key = "top-secret"

[profiles.large]
embedding_model = "large-model"
embedding_dim = 1024
auto_migrate = "never"
cache_max_entries = 7
"""


class DocsSettings(VectorCoreSettings):
    model_config = SettingsConfigDict(env_prefix="DOCS_")
    embedding_service_name: ClassVar[str | None] = "docs"


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in list(os.environ):
        if name.startswith(("VECTOR_", "DOCS_")):
            monkeypatch.delenv(name)
    path = tmp_path / "embedding.toml"
    path.write_text(CONFIG)
    monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", str(path))
    return path


def test_config_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for value in ("", "none", "NONE"):
        monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", value)
        assert get_embedding_config_path() is None
        assert load_embedding_config() is None
    monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", "~/x.toml")
    assert get_embedding_config_path() == Path.home() / "x.toml"
    monkeypatch.delenv("VECTOR_EMBEDDING_CONFIG")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert get_embedding_config_path() == tmp_path / "vector-core" / "embedding.toml"
    assert load_embedding_config() is None
    monkeypatch.delenv("XDG_CONFIG_HOME")
    assert get_embedding_config_path() == Path.home() / ".config" / "vector-core" / "embedding.toml"


@pytest.mark.parametrize(
    "text",
    [
        "active =",
        "active = 1",
        "other = 1",
        'servers = "x"',
        "servers = {a = 1}",
        "profiles = 1",
        "profiles = {a = 1}",
    ],
)
def test_invalid_config(config: Path, text: str) -> None:
    config.write_text(text)
    with pytest.raises(ValueError, match="Invalid embedding config"):
        load_embedding_config()


@pytest.mark.parametrize(
    "text",
    [
        "bogus = 1",
        "embedding_profile_name = 'b'",
        "tokenizer_path = 1",
        "model = 'x'\nembedding_model = 'y'",
    ],
)
def test_profiles_are_validated_only_when_selected(config: Path, text: str) -> None:
    content = f"{CONFIG}\n[profiles.future]\n{text}\n"
    config.write_text(content)
    assert VectorCoreSettings().active_embedding_profile == "small"
    with pytest.raises(ValueError, match="Invalid embedding config .* profile 'future'"):
        VectorCoreSettings.for_service(profile_name="future")
    with pytest.raises(ValueError, match="profile 'future'"):
        set_active_profile("future")
    assert config.read_text() == content


def test_explicit_profile_outranks_environment(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in (("MODEL", "env"), ("DIM", "768"), ("QUERY_PREFIX", "q: ")):
        monkeypatch.setenv(f"VECTOR_EMBEDDING_{name}", value)
    monkeypatch.setenv("VECTOR_QDRANT_URL", "http://qdrant.invalid")
    for selected in (
        VectorCoreSettings.for_service("docs", profile_name="small"),
        VectorCoreSettings(embedding_profile_name="small"),
    ):
        assert (selected.embedding_model, selected.embedding_dim) == ("small-model", 384)
        assert selected.embedding_query_prefix == "q: "
        assert selected.qdrant_url == "http://qdrant.invalid"
        assert selected.active_embedding_profile == "small"
    chosen = VectorCoreSettings(embedding_profile_name="small", embedding_dim=512)
    assert (chosen.embedding_model, chosen.embedding_dim) == ("small-model", 512)


def test_environment_model_disabling_a_profile_warns(
    config: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    VectorCoreSettings(embedding_model="other")
    assert not caplog.records
    monkeypatch.setenv("VECTOR_EMBEDDING_MODEL", "other")
    VectorCoreSettings()
    assert "VECTOR_EMBEDDING_MODEL" in caplog.text and "'small'" in caplog.text


def test_api_key_is_not_in_repr(config: Path) -> None:
    loaded = VectorCoreSettings()
    assert loaded.embedding_api_key == "top-secret"
    assert "top-secret" not in repr(loaded)


def test_resolution_and_mapping(config: Path) -> None:
    loaded = load_embedding_config()
    assert loaded is not None
    assert "top-secret" not in repr(loaded)
    assert resolve_profile_name(loaded) == "small"
    assert resolve_profile_name(loaded, service_name="other") == "small"
    assert resolve_profile_name(loaded, service_name="docs") == "large"
    assert resolve_profile_name(loaded, service_name="docs", profile_name="small") == "small"
    with pytest.raises(ValueError, match="large, small"):
        resolve_profile_name(loaded, profile_name="missing")
    assert profile_to_settings_kwargs(loaded.profiles["small"]) == {
        "embedding_model": "small-model",
        "embedding_dim": 384,
        "embedding_tokenizer_path": Path.home() / "small.json",
        "embedding_api_key": "top-secret",
    }


def test_settings_precedence(config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = VectorCoreSettings()
    assert (base.embedding_model, base.embedding_dim) == ("small-model", 384)
    assert base.active_embedding_profile == "small"
    docs = DocsSettings()
    assert (docs.embedding_model, docs.active_embedding_profile) == ("large-model", "large")
    assert (docs.embedding_auto_migrate, docs.cache_max_entries) == ("never", 7)
    monkeypatch.setenv("VECTOR_EMBEDDING_DIM", "768")
    assert VectorCoreSettings().embedding_dim == 768
    assert VectorCoreSettings(embedding_dim=512).embedding_dim == 512
    monkeypatch.setenv("DOCS_EMBEDDING_PROFILE_NAME", "small")
    assert DocsSettings().active_embedding_profile == "small"
    monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", "none")
    assert VectorCoreSettings().active_embedding_profile is None


def test_explicit_model_does_not_inherit_profile(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VECTOR_EMBEDDING_MODEL", "other-model")
    settings = VectorCoreSettings()
    assert (settings.embedding_model, settings.embedding_dim) == ("other-model", 0)
    assert settings.embedding_tokenizer_path is None
    assert settings.active_embedding_profile is None
    assert DocsSettings().active_embedding_profile is None
    monkeypatch.setenv("VECTOR_EMBEDDING_PROFILE_NAME", "small")
    settings = VectorCoreSettings()
    assert (settings.embedding_model, settings.embedding_dim) == ("other-model", 384)
    monkeypatch.delenv("VECTOR_EMBEDDING_PROFILE_NAME")
    monkeypatch.setenv("VECTOR_EMBEDDING_MODEL", "small-model")
    assert VectorCoreSettings().active_embedding_profile == "small"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"embedding_dimensions_param": 0},
        {"embedding_inline_migration_max_points": -1},
        {"embedding_auto_migrate": "sometimes"},
    ],
)
def test_new_settings_are_validated(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        VectorCoreSettings(**kwargs)


def test_mixin_delegates_new_settings() -> None:
    class Server(VectorCoreSettingsMixin):
        pass

    server = Server()
    assert server.embedding_auto_migrate == "always"
    assert server.embedding_inline_migration_max_points == 500
    for name in VectorCoreSettings.model_fields:
        if name.startswith("embedding_"):
            getattr(server, name)
    assert server.active_embedding_profile is None


def test_selection_round_trip(config: Path) -> None:
    config.chmod(0o640)
    assert set_active_profile("large") == config
    assert config.read_text() == CONFIG.replace('active = "small"', 'active = "large"')
    set_active_profile("small")
    set_active_profile("small", service_name="docs")
    set_active_profile("large", service_name="my server")
    loaded = load_embedding_config()
    assert loaded is not None
    assert loaded.servers == {"docs": "small", "my server": "large"}
    assert loaded.profiles == tomllib.loads(CONFIG)["profiles"]
    assert clear_server_override("my server") == config
    clear_server_override("absent")
    set_active_profile("large", service_name="docs")
    assert config.read_text() == CONFIG
    assert config.stat().st_mode & 0o777 == 0o640
    assert set(config.parent.iterdir()) == {config, config.with_suffix(".toml.lock")}
    with pytest.raises(ValueError, match="available profiles"):
        set_active_profile("missing")
    assert config.read_text() == CONFIG


@pytest.mark.parametrize("text", ["[profiles.a]\nmodel = 'm'", "[profiles.a]\n\n[servers]"])
def test_selection_is_created_when_absent(config: Path, text: str) -> None:
    config.write_text(text)
    set_active_profile("a", service_name="docs", path=config)
    set_active_profile("a", path=config)
    loaded = load_embedding_config(config)
    assert loaded is not None
    assert (loaded.active, loaded.servers) == ("a", {"docs": "a"})


def test_unsupported_layout_is_never_damaged(config: Path) -> None:
    text = "servers = {docs = 'a'}\n[profiles.a]\n"
    config.write_text(text)
    with pytest.raises(ValueError, match="edit the file directly"):
        clear_server_override("docs")
    assert config.read_text() == text


def test_selection_requires_a_config(config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config.unlink()
    assert clear_server_override("docs") == config
    with pytest.raises(ValueError, match="does not exist"):
        set_active_profile("small")
    monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", "")
    with pytest.raises(ValueError, match="disabled"):
        set_active_profile("small")


def test_selection_writes_through_a_symlink(config: Path, tmp_path: Path) -> None:
    link = tmp_path / "link.toml"
    link.symlink_to(config)
    set_active_profile("large", path=link)
    assert link.is_symlink()
    assert 'active = "large"' in config.read_text()


@pytest.mark.parametrize("broken", ["unknown = 1", "query_retry_timeout_seconds = nan"])
def test_selection_can_repair_a_broken_active_profile(
    config: Path, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    config.write_text(CONFIG.replace("dim = 384", broken))
    monkeypatch.setenv("VECTOR_FILE_LOCK_TIMEOUT", "invalid")
    set_active_profile("large")
    assert tomllib.loads(config.read_text())["active"] == "large"
    assert broken in config.read_text()
    with pytest.raises(ValueError, match="service name"):
        set_active_profile("large", service_name="")


def test_service_selections_cannot_overwrite_each_other(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config.write_text("[profiles.small]\n[profiles.large]\n")
    link = config.with_name("other.toml")
    link.symlink_to(config)
    replacing = threading.Event()
    contended = threading.Event()
    replace = os.replace
    flock = fcntl.flock

    def observe_contention(fd: int, operation: int) -> None:
        try:
            flock(fd, operation)
        except BlockingIOError:
            contended.set()
            raise

    def pause_first(temporary: str, destination: Path) -> None:
        if not replacing.is_set():
            replacing.set()
            assert contended.wait(10)
        replace(temporary, destination)

    def update_other_service() -> None:
        assert replacing.wait(10)
        set_active_profile("large", service_name="other", path=link)

    monkeypatch.setattr(fcntl, "flock", observe_contention)
    monkeypatch.setattr(os, "replace", pause_first)
    with ThreadPoolExecutor(2) as pool:
        second = pool.submit(update_other_service)
        set_active_profile("small", service_name="first", path=config)
        second.result()
    assert tomllib.loads(config.read_text())["servers"] == {"first": "small", "other": "large"}


def test_selection_rejects_invalid_profile_values_without_writing(config: Path) -> None:
    text = (
        'active = "good"\n\n'
        "[profiles.good]\n"
        'model = "model-a"\n\n'
        "[profiles.broken]\n"
        'model = "model-b"\n'
        'auto_migrate = "sometimes"\n'
    )
    config.write_text(text)
    with pytest.raises(ValueError, match="profile 'broken'"):
        set_active_profile("broken", path=config)
    assert config.read_text() == text
    with pytest.raises(ValueError, match="profile 'broken'"):
        set_active_profile("broken", service_name="docs", path=config)
    assert config.read_text() == text
