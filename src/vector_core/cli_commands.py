"""The commands of vector-core-embed. See cli.py for their arguments."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from vector_core import embeddings
from vector_core import storage as backend
from vector_core.cli_utils import emit_json, sanitize_terminal_text
from vector_core.config import (
    EmbeddingProfileConfig,
    clear_server_override,
    describe_validation_error,
    get_embedding_config_path,
    load_embedding_config,
    profile_to_settings_kwargs,
    resolve_profile_name,
    set_active_profile,
)
from vector_core.embeddings.cache import EmbeddingCache
from vector_core.embeddings.identity import EmbeddingIdentity
from vector_core.embeddings.media import MediaStore
from vector_core.errors import EmbeddingServiceError, public_url
from vector_core.settings import VectorCoreSettings, settings

_PROGRESS_INTERVAL = 2.0


class UsageError(Exception):
    """Arguments that cannot work, as opposed to a failure at work."""

    code = "invalid_input"


class ConfigError(UsageError):
    """An environment variable, config file or profile that cannot work."""

    code = "config_error"


@contextmanager
def _reading_config() -> Iterator[None]:
    """Report what is wrong with a profile, config file or setting."""
    try:
        yield
    except ValidationError as error:
        raise ConfigError(describe_validation_error(error)) from None
    except (OSError, RuntimeError, ValueError) as error:
        raise ConfigError(str(error)) from error


def error_code(error: Exception) -> str:
    """Name what failed, for a caller that reads errors as JSON."""
    from qdrant_client.http.exceptions import (  # noqa: PLC0415
        ResponseHandlingException,
        UnexpectedResponse,
    )

    if isinstance(error, EmbeddingServiceError):
        return "embedding_service_error"
    if isinstance(
        error, (backend.QdrantConnectionError, ResponseHandlingException, UnexpectedResponse)
    ):
        return "qdrant_error"
    if isinstance(error, backend.EmbeddingMigrationError):
        return "migration_failed"
    return "internal_error"


def _warn(message: str) -> None:
    print(sanitize_terminal_text(message), file=sys.stderr, flush=True)


def _note(args: argparse.Namespace, message: str) -> None:
    if not args.quiet:
        _warn(message)


def _emit(args: argparse.Namespace, data: Any, lines: Sequence[str]) -> None:
    if args.json:
        emit_json(data)
    else:
        print(sanitize_terminal_text("\n".join(lines)))


def _modalities_text(value: Any) -> Any:
    return ",".join(value) if isinstance(value, (list, tuple)) else value


# Configuration


@contextmanager
def config_scope(path: Path | None, profile: str | None) -> Iterator[None]:
    """Select a profile file and a profile for this call only."""
    selected = {}
    if path is not None:
        with _reading_config():
            path = path.expanduser()
        if not path.is_file():
            raise ConfigError(f"embedding config {path} does not exist")
        selected["VECTOR_EMBEDDING_CONFIG"] = str(path)
    if profile is not None:
        selected["VECTOR_EMBEDDING_PROFILE_NAME"] = profile
    if selected:
        # The default settings are read without the selection, unless what it replaces is wrong.
        with suppress(OSError, ValueError):
            _ = settings.cache_dir
    previous = {name: os.environ.get(name) for name in selected}
    os.environ.update(selected)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value


@_reading_config()
def _load_settings(profile: str | None, service: str | None) -> VectorCoreSettings:
    config = load_embedding_config()
    if profile is not None:
        if config is None:
            raise ConfigError(f"no embedding config found, so profile {profile!r} is unknown")
        resolve_profile_name(config, profile_name=profile)
    resolved = VectorCoreSettings.for_service(service, profile_name=profile)
    if config is not None and profile is None:
        name = resolved.active_embedding_profile or resolve_profile_name(
            config, service_name=service
        )
        _warn_overrides(config, name, resolved)
    return resolved


def _warn_overrides(
    config: EmbeddingProfileConfig, name: str | None, resolved: VectorCoreSettings
) -> None:
    """Environment settings outrank a profile that was not selected explicitly."""
    if name is None:
        return
    if resolved.active_embedding_profile is None:
        _warn(f"warning: VECTOR_EMBEDDING_MODEL overrides profile {name!r}, which is not used")
        return
    overridden = sorted(
        variable
        for field in profile_to_settings_kwargs(config.profiles[name])
        if (variable := f"VECTOR_{field.upper()}") in {key.upper() for key in os.environ}
    )
    if overridden:
        _warn(f"warning: the environment overrides profile {name!r}: {', '.join(overridden)}")


@asynccontextmanager
async def _open_storage(args: argparse.Namespace) -> AsyncIterator[backend.QdrantStorage]:
    with _reading_config():
        storage = backend.QdrantStorage(url=args.qdrant_url, api_key=args.qdrant_api_key)
    try:
        yield storage
    finally:
        await storage.close()


@asynccontextmanager
async def _open_embedder(args: argparse.Namespace) -> AsyncIterator[embeddings.EmbeddingClient]:
    with _reading_config():
        embedder = embeddings.EmbeddingClient.from_settings(
            _load_settings(args.profile, args.service)
        )
    try:
        yield embedder
    finally:
        await embedder.close()


# Profiles


@_reading_config()
def profile_list(args: argparse.Namespace) -> int:
    config = load_embedding_config()
    profiles: dict[str, dict[str, Any]] = {}
    for name, values in (config.profiles if config else {}).items():
        try:
            fields = profile_to_settings_kwargs(values)
        except ValueError as error:
            profiles[name] = {"error": str(error)}
            continue
        url = fields.get("embedding_url")
        profiles[name] = {
            "model": fields.get("embedding_model"),
            "dim": fields.get("embedding_dim"),
            "input_encoding": fields.get("embedding_input_encoding"),
            "modalities": _modalities_text(fields.get("embedding_modalities")),
            "url": public_url(url) if isinstance(url, str) else None,
            "cache_namespace": fields.get("embedding_cache_namespace"),
            "api_key": "<set>" if fields.get("embedding_api_key") else None,
        }
    active = config.active if config else None
    servers = config.servers if config else {}
    path = get_embedding_config_path()
    lines = [f"config: {path or 'disabled'}{'' if config or not path else ' (not found)'}"]
    for name, fields in profiles.items():
        shown = " ".join(f"{key}={value}" for key, value in fields.items() if value is not None)
        lines.append(f"{'*' if name == active else ' '} {name}: {shown}")
    lines += [f"server {service}: {name}" for service, name in servers.items()]
    _emit(
        args,
        {"config": path, "active": active, "servers": servers, "profiles": profiles},
        lines,
    )
    return 0


def profile_show(args: argparse.Namespace) -> int:
    resolved = _load_settings(args.name, args.service)
    values = {
        key: value
        for key, value in resolved.model_dump(mode="json").items()
        if key.startswith("embedding_")
    }
    values["embedding_api_key"] = "<set>" if resolved.embedding_api_key else None
    values["embedding_url"] = public_url(resolved.embedding_url)
    profile = resolved.active_embedding_profile
    lines = [f"profile: {profile}", *(f"{key}: {value!r}" for key, value in values.items())]
    _emit(args, {"profile": profile, "service": args.service, "settings": values}, lines)
    return 0


@_reading_config()
def profile_use(args: argparse.Namespace) -> int:
    path = set_active_profile(args.name, service_name=args.service)
    target = f"server {args.service!r}" if args.service else "the default"
    _emit(
        args,
        {"config": path, "profile": args.name, "service": args.service},
        [f"{path}: {target} now uses profile {args.name!r}"],
    )
    _note(
        args,
        "Running servers keep their old profile until restarted. "
        "Migrate large collections with `vector-core-embed migrate` before restarting them.",
    )
    return 0


@_reading_config()
def profile_unset_server(args: argparse.Namespace) -> int:
    path = clear_server_override(args.service)
    _emit(
        args,
        {"config": path, "service": args.service},
        [f"{path}: server {args.service!r} now uses the default profile"],
    )
    _note(args, "Restart the server for this to take effect.")
    return 0


# Generations


def _identity_data(identity: EmbeddingIdentity | None) -> dict[str, Any] | None:
    if identity is None:
        return None
    value = identity.to_dict()
    value.pop("endpoint_auth_fingerprint", None)
    return {**value, "document_fingerprint": identity.document_fingerprint}


def _identity_text(identity: EmbeddingIdentity | None) -> str:
    if identity is None:
        return "unknown"
    text = f"{identity.model} dim={identity.dimension} doc={identity.document_fingerprint[:12]}"
    if identity.supported_modalities != ("text",):
        text += f" modalities={','.join(identity.supported_modalities)}"
    return text


def _generation_data(info: backend.GenerationInfo) -> dict[str, Any]:
    identity = info.identity
    return {
        **{key: value for key, value in asdict(info).items() if key != "identity"},
        "model": identity.model if identity else None,
        "dimension": identity.dimension if identity else None,
        "document_fingerprint": identity.document_fingerprint[:12] if identity else None,
    }


def _generation_text(info: backend.GenerationInfo) -> str:
    return (
        f"{'*' if info.active else ' '} {info.logical_name} {info.collection} state={info.state} "
        f"epoch={info.epoch} model={_identity_text(info.identity)} points={info.points} "
        f"copied={info.copied_sources}/{info.total_sources} "
        f"previous={info.previous_collection or '-'} updated={info.updated_at or '-'}"
    )


async def status(args: argparse.Namespace) -> int:
    with _reading_config():
        config = load_embedding_config()
    path = get_embedding_config_path()
    async with _open_storage(args) as storage:
        generations = await backend.list_embedding_generations(storage, args.logical_name)
    active = config.active if config else None
    _emit(
        args,
        {
            "config": path,
            "active_profile": active,
            "generations": [_generation_data(info) for info in generations],
        },
        [
            f"config: {path or 'disabled'}",
            f"active profile: {active or '-'}",
            *([_generation_text(info) for info in generations] or ["no generations"]),
        ],
    )
    return 0


async def _make_plan(
    storage: backend.QdrantStorage,
    name: str,
    embedder: embeddings.EmbeddingClient,
    *,
    preflight: bool = True,
) -> backend.MigrationPlan:
    # The plan's own log records would repeat the warnings below.
    plan_logger = logging.getLogger("vector_core.storage.embedding_migration.plan")
    plan_logger.disabled = True
    try:
        plan = await backend.plan_embedding_migration(
            storage, name, embedder, preflight_check=preflight
        )
    finally:
        plan_logger.disabled = False
    if plan.source_collection is None:
        raise UsageError(f"no collection named {name!r}")
    if plan.reverts_superseded:
        _warn(
            f"WARNING: {plan.logical_name!r} has already moved on from this embedding model. "
            "Use `vector-core-embed rollback` to return to it, "
            "or `migrate --allow-rollback` to embed everything again."
        )
    for blocker in plan.blockers:
        _warn(f"warning: {blocker}")
    if plan.dormant_media_sources:
        _warn(
            f"warning: the target model cannot embed {plan.dormant_media_sources} media sources; "
            "they are kept without dense vectors until a capable model is migrated to"
        )
    if plan.model_info and not plan.model_info.get("model_available", True):
        _warn(f"warning: the backend does not list model {plan.target_identity.model!r}")
    return plan


async def plan(args: argparse.Namespace) -> int:
    async with _open_storage(args) as storage, _open_embedder(args) as embedder:
        if args.no_preflight and not embedder.dim:
            raise UsageError("--no-preflight needs a configured embedding dimension")
        plan = await _make_plan(
            storage, args.logical_name, embedder, preflight=not args.no_preflight
        )
    lines = [
        f"collection: {plan.source_collection or '-'}",
        f"source: {_identity_text(plan.source_identity)}",
        f"target: {_identity_text(plan.target_identity)}",
        f"needs migration: {'yes' if plan.needs_migration else 'no'}",
        f"sources: {plan.total_sources} ({plan.total_chars} characters, "
        f"{plan.missing_sources} missing text, "
        f"{plan.invalid_lineage_sources} with invalid lineage)",
        f"media sources: {plan.media_sources} ({plan.dormant_media_sources} dormant in target)",
        f"resumable: {plan.resumable_collection or '-'} ({plan.resumable_sources} copied)",
    ]
    if plan.model_info is not None:
        lines.append(f"backend: {json.dumps(plan.model_info, default=str)}")
    _emit(
        args,
        {
            **asdict(plan),
            "source_identity": _identity_data(plan.source_identity),
            "target_identity": _identity_data(plan.target_identity),
        },
        lines,
    )
    return 0


def _progress_printer() -> Callable[[backend.MigrationProgress], None]:
    started = time.monotonic()
    last_time = 0.0
    last_stage = ""

    def report(progress: backend.MigrationProgress) -> None:
        nonlocal last_time, last_stage
        now = time.monotonic()
        done = progress.copied_sources >= progress.total_sources
        if progress.stage == last_stage and not done and now - last_time < _PROGRESS_INTERVAL:
            return
        last_time, last_stage = now, progress.stage
        total = progress.total_sources
        percent = 100 * progress.copied_sources / total if total else 100.0
        _warn(
            f"[{progress.stage}] {progress.copied_sources}/{total} ({percent:.1f}%) "
            f"{now - started:.0f}s"
        )

    return report


def _emit_result(args: argparse.Namespace, result: backend.MigrationResult) -> None:
    _emit(
        args,
        {**asdict(result), "identity": _identity_data(result.identity)},
        [
            f"{result.logical_name}: {result.state} {result.target_collection} "
            f"({_identity_text(result.identity)}, epoch {result.epoch})",
            f"embedded {result.embedded_sources}, reused {result.reused_sources}, "
            f"deleted {result.deleted_sources}"
            + (f", dormant {result.dormant_sources}" if result.dormant_sources else ""),
        ],
    )


async def migrate(args: argparse.Namespace) -> int:
    from vector_core.storage.embedding_migration import (  # noqa: PLC0415
        _finish_first_publication,
        _MissingAliasError,
        resolve_shared_embedding_text,
    )

    async with _open_storage(args) as storage, _open_embedder(args) as embedder:
        try:
            plan = await _make_plan(storage, args.logical_name, embedder)
        except _MissingAliasError:
            await _finish_first_publication(
                storage, args.logical_name, resolve_shared_embedding_text
            )
            plan = await _make_plan(storage, args.logical_name, embedder)
        if plan.reverts_superseded and not args.allow_rollback:
            raise UsageError("refusing to migrate back to a superseded embedding model")
        result = await backend.run_embedding_migration(
            storage,
            args.logical_name,
            embedder,
            resume=not args.no_resume,
            build_only=args.build_only,
            copy_batch_points=args.batch_points,
            progress_callback=None if args.quiet else _progress_printer(),
        )
    _emit_result(args, result)
    if result.state == "built":
        _note(args, "Not published. Run migrate again without --build-only to publish.")
    elif result.state == "published":
        _note(args, "Restart servers still running with the previous embedding profile.")
    return 0


async def _rollback_target(storage: backend.QdrantStorage, name: str) -> str | None:
    """The generation the active one replaced, unless a rollback made it active.

    A retry, after a result that never arrived, must not undo the rollback. The
    caller passes the target on, so of two concurrent rollbacks one fails.
    """
    generations = await backend.list_embedding_generations(storage, name)
    active = next((info for info in generations if info.active), None)
    if active is None or active.previous_collection is None:
        return None
    # A migration builds a generation from the one it replaces; a rollback does not.
    if active.source_collection != active.previous_collection:
        raise UsageError(
            f"{name!r} was already rolled back to {active.collection!r}; "
            f"to return to the newer generation, pass --target {active.previous_collection}"
        )
    return active.previous_collection


async def rollback(args: argparse.Namespace) -> int:
    from vector_core.storage.embedding_migration import _EmbedderRequiredError  # noqa: PLC0415

    async with _open_storage(args) as storage:
        target = args.target or await _rollback_target(storage, args.logical_name)
        if args.profile is not None or args.service is not None:
            async with _open_embedder(args) as embedder:
                result = await backend.rollback_embedding_migration(
                    storage, args.logical_name, target_collection=target, embedder=embedder
                )
        else:
            try:
                result = await backend.rollback_embedding_migration(
                    storage, args.logical_name, target_collection=target, embedder=None
                )
            except backend.EmbeddingMigrationError as error:
                if isinstance(error, _EmbedderRequiredError) or isinstance(
                    error.__cause__, _EmbedderRequiredError
                ):
                    raise UsageError(
                        "points were added or changed since cutover and must be embedded with "
                        "the previous model; pass --profile NAME (or --service SERVICE) to "
                        "select it. Nothing was changed."
                    ) from error
                raise
    _emit_result(args, result)
    _note(args, "Select the matching profile and restart running servers.")
    return 0


async def prune(args: argparse.Namespace) -> int:
    async with _open_storage(args) as storage:
        pruned = await backend.prune_embedding_generations(
            storage,
            args.logical_name,
            keep_retained=args.keep,
            include_building=args.include_building,
            dry_run=not args.apply,
        )
    verb = "deleted" if args.apply else "would delete"
    _emit(
        args,
        {"applied": args.apply, "generations": [_generation_data(info) for info in pruned]},
        [f"{verb}: {_generation_text(info).strip()}" for info in pruned] or ["nothing to prune"],
    )
    if pruned and not args.apply:
        _note(args, "Dry run. Pass --apply to delete.")
    return 0


# Media


async def media_gc(args: argparse.Namespace) -> int:
    from vector_core.storage.embedding_migration import referenced_media  # noqa: PLC0415

    async with _open_storage(args) as storage:
        referenced = await referenced_media(storage)
    store = MediaStore((args.data_dir or settings.shared_data_dir).expanduser() / "media")
    result = store.gc(referenced, min_age_days=args.days, dry_run=not args.apply)
    verb = "deleted" if args.apply else "would delete"
    _emit(
        args,
        {"root": store.root, "applied": args.apply, **asdict(result)},
        [
            f"{store.root}: {verb} {len(result.deleted)} of {result.total_blobs} blobs "
            f"({result.freed_bytes} bytes); {result.referenced} referenced, "
            f"{result.kept_recent} unreferenced but newer than {args.days:g} days"
        ],
    )
    if result.deleted and not args.apply:
        _note(args, "Dry run. Pass --apply to delete.")
    return 0


# Cache


@contextmanager
def _open_cache(args: argparse.Namespace) -> Iterator[tuple[Path, EmbeddingCache | None]]:
    """Open the embedding cache, without creating one that does not exist."""
    with _reading_config():
        path = (args.cache_dir or settings.cache_dir).expanduser() / "embeddings.db"
        cache = EmbeddingCache(path) if path.is_file() else None
    if cache is None:
        yield path, None
        return
    try:
        yield path, cache
    finally:
        cache.close()


def cache_stats(args: argparse.Namespace) -> int:
    with _open_cache(args) as (path, cache):
        stats: dict[str, Any] = {"entries": 0, "by_namespace": [], "db_size_bytes": 0}
        if cache is not None:
            stats = cache.stats()
    # Hits and misses count this process only.
    data = {key: stats[key] for key in ("entries", "by_namespace", "db_size_bytes")}
    _emit(
        args,
        {"path": path, **data},
        [
            f"{path}: {data['entries']} entries, {data['db_size_bytes']} bytes",
            *(
                f"  {group['namespace'] or '(untagged)'} dim={group['dim']}: {group['entries']}"
                for group in data["by_namespace"]
            ),
        ],
    )
    return 0


def cache_purge(args: argparse.Namespace) -> int:
    with _open_cache(args) as (path, cache):
        if cache is None:
            entries = 0
        elif not args.apply:
            entries = sum(
                group["entries"]
                for group in cache.stats()["by_namespace"]
                if args.all or group["namespace"] == args.namespace
            )
        elif args.all:
            entries = cache.clear_all()
        else:
            entries = cache.delete_by_namespace(args.namespace)
    _emit(
        args,
        {"path": path, "namespace": args.namespace, "applied": args.apply, "entries": entries},
        [f"{path}: {'deleted' if args.apply else 'would delete'} {entries} entries"],
    )
    if entries and not args.apply:
        _note(args, "Dry run. Pass --apply to delete.")
    return 0
