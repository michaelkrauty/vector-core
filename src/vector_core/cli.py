"""Operator commands for embedding profiles, migrations and the embedding cache."""

import argparse
import asyncio
import inspect
import json
import math
import os
import re
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from vector_core.config import (
    EmbeddingProfileConfig,
    clear_server_override,
    get_embedding_config_path,
    load_embedding_config,
    profile_to_settings_kwargs,
    resolve_profile_name,
    set_active_profile,
)
from vector_core.embeddings.cache import EmbeddingCache
from vector_core.embeddings.client import EmbeddingClient
from vector_core.embeddings.identity import EmbeddingIdentity
from vector_core.embeddings.media import MediaStore
from vector_core.settings import VectorCoreSettings, settings
from vector_core.storage.embedding_migration import (
    EmbeddingMigrationError,
    GenerationInfo,
    MigrationPlan,
    MigrationProgress,
    MigrationResult,
    _EmbedderRequiredError,
    list_embedding_generations,
    plan_embedding_migration,
    prune_embedding_generations,
    referenced_media,
    rollback_embedding_migration,
    run_embedding_migration,
)
from vector_core.storage.qdrant import QdrantStorage

_PROGRESS_INTERVAL = 2.0
_CONFIG_ENV = "VECTOR_EMBEDDING_CONFIG"


class _CliError(Exception):
    """A failure whose message is all the operator needs."""


def _note(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _emit(args: argparse.Namespace, data: Any, lines: Sequence[str]) -> None:
    print(json.dumps(data, indent=2, default=str) if args.json else "\n".join(lines))


def _redact_url(url: str) -> str:
    return re.sub(r"//[^/?#]*@", "//<redacted>@", url)


def _modalities_text(value: Any) -> Any:
    return ",".join(value) if isinstance(value, (list, tuple)) else value


# Configuration


@contextmanager
def _config_scope(path: Path | None) -> Iterator[None]:
    """Select a profile file for this call only."""
    if path is None:
        yield
        return
    path = path.expanduser()
    if not path.is_file():
        raise _CliError(f"embedding config {path} does not exist")
    previous = os.environ.get(_CONFIG_ENV)
    os.environ[_CONFIG_ENV] = str(path)
    try:
        yield
    finally:
        if previous is None:
            del os.environ[_CONFIG_ENV]
        else:
            os.environ[_CONFIG_ENV] = previous


def _load_settings(profile: str | None, service: str | None) -> VectorCoreSettings:
    config = load_embedding_config()
    if profile is not None:
        if config is None:
            raise _CliError(f"no embedding config found, so profile {profile!r} is unknown")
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
        _note(f"warning: VECTOR_EMBEDDING_MODEL overrides profile {name!r}, which is not used")
        return
    overridden = sorted(
        variable
        for field in profile_to_settings_kwargs(config.profiles[name])
        if (variable := f"VECTOR_{field.upper()}") in {key.upper() for key in os.environ}
    )
    if overridden:
        _note(f"warning: the environment overrides profile {name!r}: {', '.join(overridden)}")


@asynccontextmanager
async def _open_storage(args: argparse.Namespace) -> AsyncIterator[QdrantStorage]:
    storage = QdrantStorage(url=args.qdrant_url, api_key=args.qdrant_api_key)
    try:
        yield storage
    finally:
        await storage.close()


@asynccontextmanager
async def _open_embedder(args: argparse.Namespace) -> AsyncIterator[EmbeddingClient]:
    embedder = EmbeddingClient.from_settings(_load_settings(args.profile, args.service))
    try:
        yield embedder
    finally:
        await embedder.close()


# Profiles


def _profile_list(args: argparse.Namespace) -> int:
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
            "url": _redact_url(url) if isinstance(url, str) else None,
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


def _profile_show(args: argparse.Namespace) -> int:
    resolved = _load_settings(args.name, args.service)
    values = {
        key: value
        for key, value in resolved.model_dump(mode="json").items()
        if key.startswith("embedding_")
    }
    values["embedding_api_key"] = "<set>" if resolved.embedding_api_key else None
    values["embedding_url"] = _redact_url(resolved.embedding_url)
    profile = resolved.active_embedding_profile
    lines = [f"profile: {profile}", *(f"{key}: {value!r}" for key, value in values.items())]
    _emit(args, {"profile": profile, "service": args.service, "settings": values}, lines)
    return 0


def _profile_use(args: argparse.Namespace) -> int:
    path = set_active_profile(args.name, service_name=args.service)
    target = f"server {args.service!r}" if args.service else "the default"
    _emit(
        args,
        {"config": path, "profile": args.name, "service": args.service},
        [f"{path}: {target} now uses profile {args.name!r}"],
    )
    _note(
        "Running servers keep their old profile until restarted. "
        "Migrate large collections with `vector-core-embed migrate` before restarting them."
    )
    return 0


def _profile_unset_server(args: argparse.Namespace) -> int:
    path = clear_server_override(args.service)
    _emit(
        args,
        {"config": path, "service": args.service},
        [f"{path}: server {args.service!r} now uses the default profile"],
    )
    _note("Restart the server for this to take effect.")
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


def _generation_data(info: GenerationInfo) -> dict[str, Any]:
    identity = info.identity
    return {
        **{key: value for key, value in asdict(info).items() if key != "identity"},
        "model": identity.model if identity else None,
        "dimension": identity.dimension if identity else None,
        "document_fingerprint": identity.document_fingerprint[:12] if identity else None,
    }


def _generation_text(info: GenerationInfo) -> str:
    return (
        f"{'*' if info.active else ' '} {info.logical_name} {info.collection} state={info.state} "
        f"epoch={info.epoch} model={_identity_text(info.identity)} points={info.points} "
        f"copied={info.copied_sources}/{info.total_sources} "
        f"previous={info.previous_collection or '-'} updated={info.updated_at or '-'}"
    )


async def _status(args: argparse.Namespace) -> int:
    config = load_embedding_config()
    path = get_embedding_config_path()
    async with _open_storage(args) as storage:
        generations = await list_embedding_generations(storage, args.logical_name)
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


def _warn_plan(plan: MigrationPlan) -> None:
    if plan.reverts_superseded:
        _note(
            f"WARNING: {plan.logical_name!r} has already moved on from this embedding model. "
            "Use `vector-core-embed rollback` to return to it, "
            "or `migrate --allow-rollback` to embed everything again."
        )
    if plan.missing_sources:
        _note(f"warning: {plan.missing_sources} sources have no recoverable text")
    if plan.dormant_media_sources:
        _note(
            f"warning: the target model cannot embed {plan.dormant_media_sources} media sources; "
            "they are kept without dense vectors until a capable model is migrated to"
        )
    if plan.model_info and not plan.model_info.get("model_available", True):
        _note(f"warning: the backend does not list model {plan.target_identity.model!r}")


async def _plan(args: argparse.Namespace) -> int:
    async with _open_storage(args) as storage, _open_embedder(args) as embedder:
        plan = await plan_embedding_migration(
            storage, args.logical_name, embedder, preflight_check=not args.no_preflight
        )
    _warn_plan(plan)
    lines = [
        f"collection: {plan.source_collection or '-'}",
        f"source: {_identity_text(plan.source_identity)}",
        f"target: {_identity_text(plan.target_identity)}",
        f"needs migration: {'yes' if plan.needs_migration else 'no'}",
        f"sources: {plan.total_sources} ({plan.total_chars} characters, "
        f"{plan.missing_sources} missing text)",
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


def _progress_printer() -> Callable[[MigrationProgress], None]:
    started = time.monotonic()
    last_time = 0.0
    last_stage = ""

    def report(progress: MigrationProgress) -> None:
        nonlocal last_time, last_stage
        now = time.monotonic()
        done = progress.copied_sources >= progress.total_sources
        if progress.stage == last_stage and not done and now - last_time < _PROGRESS_INTERVAL:
            return
        last_time, last_stage = now, progress.stage
        total = progress.total_sources
        percent = 100 * progress.copied_sources / total if total else 100.0
        _note(
            f"[{progress.stage}] {progress.copied_sources}/{total} ({percent:.1f}%) "
            f"{now - started:.0f}s"
        )

    return report


def _emit_result(args: argparse.Namespace, result: MigrationResult) -> None:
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


async def _migrate(args: argparse.Namespace) -> int:
    async with _open_storage(args) as storage, _open_embedder(args) as embedder:
        plan = await plan_embedding_migration(storage, args.logical_name, embedder)
        _warn_plan(plan)
        if plan.reverts_superseded and not args.allow_rollback:
            raise _CliError("refusing to migrate back to a superseded embedding model")
        result = await run_embedding_migration(
            storage,
            args.logical_name,
            embedder,
            resume=not args.no_resume,
            build_only=args.build_only,
            copy_batch_points=args.batch_points,
            progress_callback=_progress_printer(),
        )
    _emit_result(args, result)
    if result.state == "built":
        _note("Not published. Run migrate again without --build-only to catch up and publish.")
    elif result.state == "published":
        _note("Restart servers still running with the previous embedding profile.")
    return 0


async def _rollback(args: argparse.Namespace) -> int:
    async with _open_storage(args) as storage:
        if args.profile is not None or args.service is not None:
            async with _open_embedder(args) as embedder:
                result = await rollback_embedding_migration(
                    storage, args.logical_name, target_collection=args.target, embedder=embedder
                )
        else:
            try:
                result = await rollback_embedding_migration(
                    storage, args.logical_name, target_collection=args.target, embedder=None
                )
            except EmbeddingMigrationError as error:
                if isinstance(error, _EmbedderRequiredError) or isinstance(
                    error.__cause__, _EmbedderRequiredError
                ):
                    raise _CliError(
                        "points were added or changed since cutover and must be embedded with "
                        "the previous model; pass --profile NAME (or --service SERVICE) to "
                        "select it. Nothing was changed."
                    ) from error
                raise
    _emit_result(args, result)
    _note("Select the matching profile and restart running servers.")
    return 0


async def _prune(args: argparse.Namespace) -> int:
    async with _open_storage(args) as storage:
        pruned = await prune_embedding_generations(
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
        _note("Dry run. Pass --apply to delete.")
    return 0


# Media


async def _media_gc(args: argparse.Namespace) -> int:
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
        _note("Dry run. Pass --apply to delete.")
    return 0


# Cache


@contextmanager
def _open_cache(args: argparse.Namespace) -> Iterator[tuple[Path, EmbeddingCache | None]]:
    """Open the embedding cache, without creating one that does not exist."""
    path = (args.cache_dir or settings.cache_dir).expanduser() / "embeddings.db"
    if not path.is_file():
        yield path, None
        return
    cache = EmbeddingCache(path)
    try:
        yield path, cache
    finally:
        cache.close()


def _cache_stats(args: argparse.Namespace) -> int:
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


def _cache_purge(args: argparse.Namespace) -> int:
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
        _note("Dry run. Pass --apply to delete.")
    return 0


# Arguments


def _integer(minimum: int) -> Callable[[str], int]:
    def integer(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return value

    return integer


def _days(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be a non-negative finite number")
    return value


def _parser() -> argparse.ArgumentParser:  # noqa: PLR0915
    def options() -> argparse.ArgumentParser:
        return argparse.ArgumentParser(add_help=False)

    output = options()
    output.add_argument("--json", action="store_true", help="print JSON on stdout")
    config = options()
    config.add_argument("--config", type=Path, metavar="PATH", help="embedding profile file")
    qdrant = options()
    qdrant.add_argument("--qdrant-url", metavar="URL")
    qdrant.add_argument(
        "--qdrant-api-key", metavar="KEY", help="prefer VECTOR_QDRANT_API_KEY, which ps cannot show"
    )
    select = options()
    select.add_argument("--profile", metavar="NAME", help="embedding profile to use")
    select.add_argument("--service", metavar="SERVICE", help="use this server's profile")
    apply = options()
    apply.add_argument("--apply", action="store_true", help="delete; the default is a dry run")
    directory = options()
    directory.add_argument("--cache-dir", type=Path, metavar="PATH")

    parser = argparse.ArgumentParser(prog="vector-core-embed", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(
        group: Any, name: str, run: Callable[[argparse.Namespace], Any], text: str, *parents: Any
    ) -> argparse.ArgumentParser:
        command: argparse.ArgumentParser = group.add_parser(
            name, help=text, description=text, parents=[output, *parents]
        )
        command.set_defaults(run=run)
        return command

    profile = commands.add_parser("profile", help="list and select embedding profiles")
    profiles = profile.add_subparsers(dest="subcommand", required=True)
    add(profiles, "list", _profile_list, "list profiles", config)
    sub = add(profiles, "show", _profile_show, "show effective embedding settings", config)
    sub.add_argument("name", nargs="?")
    sub.add_argument("--service")
    sub = add(profiles, "use", _profile_use, "select a profile", config)
    sub.add_argument("name")
    sub.add_argument("--service", help="select it for this server only")
    sub = add(profiles, "unset-server", _profile_unset_server, "remove a server override", config)
    sub.add_argument("service")

    sub = add(commands, "status", _status, "list collection generations", qdrant, config)
    sub.add_argument("logical_name", nargs="?")
    sub = add(commands, "plan", _plan, "inspect a migration", qdrant, config, select)
    sub.add_argument("logical_name")
    sub.add_argument(
        "--no-preflight",
        action="store_true",
        help="do not contact the embedding backend; needs a configured dimension",
    )
    sub = add(commands, "migrate", _migrate, "re-embed and publish", qdrant, config, select)
    sub.add_argument("logical_name")
    sub.add_argument("--no-resume", action="store_true", help="ignore an interrupted build")
    sub.add_argument("--build-only", action="store_true", help="build without publishing")
    sub.add_argument("--batch-points", type=_integer(1), default=8, metavar="N")
    sub.add_argument(
        "--allow-rollback", action="store_true", help="allow returning to a superseded model"
    )
    sub = add(
        commands, "rollback", _rollback, "publish a retained generation", qdrant, config, select
    )
    sub.add_argument("logical_name")
    sub.add_argument("--target", metavar="COLLECTION", help="default: the previous generation")
    sub = add(commands, "prune", _prune, "delete unneeded generations", qdrant, apply)
    sub.add_argument("logical_name", nargs="?")
    sub.add_argument("--keep", type=_integer(0), default=1, metavar="N", help="default: 1")
    sub.add_argument(
        "--include-building", action="store_true", help="also delete interrupted builds"
    )

    cache = commands.add_parser("cache", help="inspect or purge the embedding cache")
    caches = cache.add_subparsers(dest="subcommand", required=True)
    add(caches, "stats", _cache_stats, "count cached embeddings", directory)
    sub = add(caches, "purge", _cache_purge, "delete cached embeddings", directory, apply)
    which = sub.add_mutually_exclusive_group(required=True)
    which.add_argument("--namespace", metavar="NS", help="'' selects untagged entries")
    which.add_argument("--all", action="store_true")

    media = commands.add_parser("media", help="manage stored media")
    medias = media.add_subparsers(dest="subcommand", required=True)
    sub = add(medias, "gc", _media_gc, "delete media no collection references", qdrant, apply)
    sub.allow_abbrev = False
    sub.add_argument(
        "--days", type=_days, default=7.0, metavar="N", help="minimum blob age; default: 7"
    )
    sub.add_argument("--data-dir", type=Path, metavar="PATH", help="shared data directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        with _config_scope(getattr(args, "config", None)):
            if inspect.iscoroutinefunction(args.run):
                return int(asyncio.run(args.run(args)))
            return int(args.run(args))
    except KeyboardInterrupt:
        hint = ""
        if args.command == "migrate":
            hint = "; a candidate still building is preserved, run migrate again to resume it"
        _note(f"interrupted{hint}")
        return 130
    except ValidationError as error:
        # The default message quotes input values, which may include an API key.
        for item in error.errors(include_input=False, include_context=False, include_url=False):
            _note(f"error: {'.'.join(map(str, item['loc'])) or 'settings'}: {item['msg']}")
    except _CliError as error:
        _note(f"error: {error}")
    except Exception as error:
        _note(f"error: {error or type(error).__name__}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
