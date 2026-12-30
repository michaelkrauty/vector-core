"""Named embedding profiles shared by every server through one TOML file."""

import json
import math
import os
import re
import shutil
import tempfile
import tomllib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

_PROFILE_KEYS = (
    "url",
    "model",
    "dim",
    "batch_size",
    "concurrency",
    "global_concurrency",
    "timeout",
    "document_priority",
    "document_retry_timeout_seconds",
    "query_retry_timeout_seconds",
    "profile",
    "query_instruction",
    "query_prefix",
    "document_prefix",
    "query_suffix",
    "document_suffix",
    "query_request_instruction",
    "document_request_instruction",
    "dimensions_param",
    "api_key",
    "tokenizer_path",
    "input_encoding",
    "max_input_tokens",
    "tokenizer_add_special_tokens",
    "reserved_tokens",
    "max_input_bytes",
    "max_text_chars",
    "max_request_bytes",
    "cache_namespace",
    "auto_migrate",
    "inline_migration_max_points",
    "modalities",
    "media_max_pixels",
    "media_max_dimension",
    "media_format",
    "media_jpeg_quality",
    "visual_query_instruction",
)
MODALITIES = frozenset({"text", "image"})
_SETTINGS_FIELDS = {
    **{key: f"embedding_{key}" for key in _PROFILE_KEYS},
    **{f"embedding_{key}": f"embedding_{key}" for key in _PROFILE_KEYS},
    "cache_max_entries": "cache_max_entries",
}


@dataclass(frozen=True)
class EmbeddingProfileConfig:
    """Parsed embedding profile file."""

    path: Path
    active: str | None
    servers: dict[str, str]
    profiles: dict[str, dict[str, Any]] = field(repr=False)  # May contain API keys.


def get_embedding_config_path() -> Path | None:
    """Return the profile file path, or None when ``VECTOR_EMBEDDING_CONFIG`` disables it."""
    override = os.environ.get("VECTOR_EMBEDDING_CONFIG")
    if override is not None:
        return None if override.lower() in {"", "none"} else Path(override).expanduser()
    config_home = os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")
    return Path(config_home) / "vector-core" / "embedding.toml"


def normalize_modalities(value: object) -> tuple[str, ...]:
    """Sorted, deduplicated embedding modalities, which must include text.

    Accepts a list or a comma-separated string, as the environment provides.
    """
    if isinstance(value, str):
        value = [item.strip() for item in value.split(",") if item.strip()]
    if not isinstance(value, (list, tuple, set, frozenset)) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError("Embedding modalities must be a list of strings")
    modalities = tuple(sorted({item.strip() for item in value} - {""}))
    if "text" not in modalities or not set(modalities) <= MODALITIES:
        raise ValueError(
            f"Embedding modalities must include 'text' and be among {sorted(MODALITIES)}"
        )
    return modalities


def finite_number(name: str, value: float, *, maximum: float = math.inf) -> float:
    """Return ``value`` if it is from 0 to ``maximum``, and neither nan nor infinite."""
    if not (math.isfinite(value) and 0 <= value <= maximum):
        allowed = "non-negative" if maximum == math.inf else f"between 0 and {maximum:g}"
        raise ValueError(f"{name} must be a finite number and {allowed}, got {value}")
    return value


def load_embedding_config(path: Path | None = None) -> EmbeddingProfileConfig | None:
    """Load and validate the profile file. None means it is disabled or absent."""
    path = path or get_embedding_config_path()
    if path is None:
        return None
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        return _parse(content.decode("utf-8"), path)
    except ValueError as error:
        raise ValueError(f"Invalid embedding config {path}: {error}") from error


def _parse(text: str, path: Path) -> EmbeddingProfileConfig:
    data = tomllib.loads(text)
    if unknown := sorted(data.keys() - {"active", "servers", "profiles"}):
        raise ValueError(f"unknown keys: {', '.join(unknown)}")
    active = data.get("active")
    if active is not None and not isinstance(active, str):
        raise ValueError("'active' must be a string")
    servers = data.get("servers", {})
    if not isinstance(servers, dict) or not all(isinstance(v, str) for v in servers.values()):
        raise ValueError("'servers' must be a table of profile names")
    profiles = data.get("profiles", {})
    if not isinstance(profiles, dict) or not all(isinstance(v, dict) for v in profiles.values()):
        raise ValueError("'profiles' must be a table of tables")
    # Profiles are validated when used: another one may have a newer release's keys.
    return EmbeddingProfileConfig(path, active, servers, profiles)


def resolve_profile_name(
    config: EmbeddingProfileConfig,
    *,
    service_name: str | None = None,
    profile_name: str | None = None,
) -> str | None:
    """Choose the explicit profile, then the server override, then the active profile."""
    name = profile_name or (service_name and config.servers.get(service_name)) or config.active
    if not name:
        return None
    if name not in config.profiles:
        available = ", ".join(sorted(config.profiles)) or "none"
        raise ValueError(f"Unknown embedding profile {name!r}; available profiles: {available}")
    return name


def profile_to_settings_kwargs(profile_data: Mapping[str, Any]) -> dict[str, Any]:
    """Translate short or full profile keys to ``VectorCoreSettings`` field names."""
    result: dict[str, Any] = {}
    for key, value in profile_data.items():
        name = _SETTINGS_FIELDS.get(key)
        if name is None:
            raise ValueError(f"unknown embedding profile key {key!r}")
        if name in result:
            raise ValueError(f"embedding profile sets {name!r} twice")
        if name == "embedding_tokenizer_path":
            if not isinstance(value, (str, Path)):
                raise ValueError("'tokenizer_path' must be a string")
            result[name] = Path(value).expanduser()
        else:
            result[name] = value
    return result


def selected_profile_kwargs(config: EmbeddingProfileConfig, name: str) -> dict[str, Any]:
    """Validate and translate one profile, naming it in any error."""
    try:
        return profile_to_settings_kwargs(config.profiles[name])
    except ValueError as error:
        raise ValueError(
            f"Invalid embedding config {config.path}: profile {name!r}: {error}"
        ) from error


def set_active_profile(
    profile_name: str, *, service_name: str | None = None, path: Path | None = None
) -> Path:
    """Select a profile globally, or for one server, and return the updated file's path."""
    path = _require_path(path)
    if not profile_name:
        raise ValueError("An embedding profile name is required")
    if service_name is not None and not service_name.strip():
        raise ValueError("A service name is required")
    with _locked_config(path) as config:
        if config is None:
            raise ValueError(f"Embedding config {path} does not exist")
        resolve_profile_name(config, profile_name=profile_name)
        kwargs = selected_profile_kwargs(config, profile_name)
        _validate_profile_settings(kwargs, config.path, profile_name)
        if service_name is None:
            _update(config.path, None, "active", profile_name)
        else:
            _update(config.path, "servers", service_name, profile_name)
    return path


def describe_validation_error(error: ValidationError) -> str:
    """Name each invalid field without quoting its value, which may be a secret."""
    items = error.errors(include_input=False, include_context=False, include_url=False)
    return "; ".join(
        f"{'.'.join(map(str, item['loc'])) or 'settings'}: {item['msg']}" for item in items
    )


def _validate_profile_settings(
    kwargs: Mapping[str, Any], path: Path, name: str
) -> None:
    """Validate translated profile values against VectorCoreSettings."""
    from vector_core.settings import _ProfileSettings  # noqa: PLC0415

    try:
        _ProfileSettings(**kwargs)
    except ValidationError as error:
        raise ValueError(
            f"Invalid embedding config {path}: profile {name!r}: "
            f"{describe_validation_error(error)}"
        ) from None


def clear_server_override(service_name: str, *, path: Path | None = None) -> Path:
    """Remove one server's override, if any, and return the config file's path."""
    path = _require_path(path)
    with _locked_config(path) as config:
        if config is not None and service_name in config.servers:
            _update(config.path, "servers", service_name, None)
    return path


@contextmanager
def _locked_config(path: Path) -> Iterator[EmbeddingProfileConfig | None]:
    """Serialize selections even through symlinks and across atomic replacements."""
    from vector_core.utils.locking import file_lock  # noqa: PLC0415

    destination = path.resolve()
    if not destination.exists():
        yield None
        return
    # Do not read the timeout from settings: the current profile may be invalid.
    with file_lock(destination, timeout=10.0):
        yield load_embedding_config(destination)


def _require_path(path: Path | None) -> Path:
    path = path or get_embedding_config_path()
    if path is None:
        raise ValueError("Embedding config is disabled by VECTOR_EMBEDDING_CONFIG")
    return path


def _layout(text: str) -> dict[str, Any]:
    # Compare float spellings, not values: an unused profile can contain NaN,
    # which never compares equal. The tuple distinguishes it from a TOML string.
    return tomllib.loads(text, parse_float=lambda token: (token,))


def _update(path: Path, table: str | None, key: str, value: str | None) -> None:
    """Set or remove one string, preserving comments and layout, and replace the file atomically."""
    text = path.read_bytes().decode("utf-8")
    expected = _layout(text)
    target = expected if table is None else expected.setdefault(table, {})
    if value is None:
        target.pop(key)
    else:
        target[key] = value
    updated = _edit_toml(text, table, key, value)
    # The line edit does not understand all TOML. Never write what it got wrong.
    try:
        correct = _layout(updated) == expected
    except tomllib.TOMLDecodeError:
        correct = False
    if not correct:
        raise ValueError(f"Cannot update {key!r} in the layout of {path}; edit the file directly")

    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(updated.encode("utf-8"))
            file.flush()
            os.fsync(file.fileno())
        shutil.copymode(path, temporary)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _edit_toml(text: str, table: str | None, key: str, value: str | None) -> str:
    lines = text.splitlines(keepends=True)
    headers = [i for i, line in enumerate(lines) if line.lstrip().startswith("[")]
    start = 0
    if table is not None:
        header = re.compile(rf"\s*\[\s*{re.escape(table)}\s*\]")
        found = next((i for i in headers if header.match(lines[i])), None)
        if found is None:
            if lines and not lines[-1].endswith("\n"):
                lines[-1] += "\n"
            lines.append(f"\n[{table}]\n")
            found = len(lines) - 1
        start = found + 1
    end = next((i for i in headers if i >= start), len(lines))

    quoted_key = json.dumps(key, ensure_ascii=False)
    bare = re.escape(key)
    assignment = re.compile(
        rf"""(\s*(?:{bare}|{re.escape(quoted_key)}|'{bare}')\s*=\s*)"""
        r"""(?:"(?:[^"\\]|\\.)*"|'[^']*')(.*)""",
        re.DOTALL,
    )
    toml_value = json.dumps(value, ensure_ascii=False)
    for i in range(start, end):
        if match := assignment.fullmatch(lines[i]):
            lines[i] = "" if value is None else f"{match[1]}{toml_value}{match[2]}"
            return "".join(lines)
    if value is not None:
        toml_key = key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else quoted_key
        if start and not lines[start - 1].endswith("\n"):
            lines[start - 1] += "\n"
        lines.insert(start, f"{toml_key} = {toml_value}\n")
    return "".join(lines)
