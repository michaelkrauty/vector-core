"""Operator commands for embedding profiles, migrations and the embedding cache."""

import argparse
import asyncio
import inspect
import math
import sys
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any, NoReturn

from vector_core import __version__
from vector_core.cli_utils import emit_error, run_cli
from vector_core.errors import redact_url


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


def _add_output_options(parser: argparse.ArgumentParser, **default: Any) -> None:
    parser.add_argument(
        "--json", action="store_true", help="print JSON on stdout, including errors", **default
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="print only results, warnings and errors",
        **default,
    )


def _api_keys(argv: Sequence[str]) -> list[str]:
    """What follows --qdrant-api-key, in either form."""
    option = "--qdrant-api-key"
    separate = [value for name, value in pairwise(argv) if name == option]
    joined = [arg.removeprefix(f"{option}=") for arg in argv if arg.startswith(f"{option}=")]
    return [*filter(None, separate), *filter(None, joined)]


def _parser(argv: Sequence[str] = ()) -> argparse.ArgumentParser:  # noqa: PLR0915
    class Parser(argparse.ArgumentParser):
        """Used for every subcommand too, so none accepts `--app` for `--apply`."""

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**{"allow_abbrev": False, **kwargs})

        def error(self, message: str) -> NoReturn:
            # It quotes arguments in the wrong place, which can be credentials.
            for key in _api_keys(argv):
                for quoted in (key, repr(key)[1:-1]):
                    message = message.replace(quoted, "<redacted>")
            message = redact_url(message)
            if "--json" in argv:
                emit_error("invalid_input", message, json_mode=True)
                self.exit(2)
            super().error(message)

    def options() -> Parser:
        return Parser(add_help=False)

    # Accepted before and after the subcommand. The second place must not have a
    # default, which would overwrite what was given in the first.
    output = options()
    _add_output_options(output, default=argparse.SUPPRESS)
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

    parser = Parser(prog="vector-core-embed", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    _add_output_options(parser)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(  # noqa: PLR0917
        group: Any, name: str, run: str, text: str, *parents: Any
    ) -> argparse.ArgumentParser:
        command: argparse.ArgumentParser = group.add_parser(
            name, help=text, description=text, parents=[output, *parents]
        )
        command.set_defaults(run=run)
        return command

    profile = commands.add_parser(
        "profile", help="list and select embedding profiles", parents=[output]
    )
    profiles = profile.add_subparsers(dest="subcommand", required=True)
    add(profiles, "list", "profile_list", "list profiles", config)
    sub = add(profiles, "show", "profile_show", "show effective embedding settings", config)
    sub.add_argument("name", nargs="?")
    sub.add_argument("--service")
    sub = add(profiles, "use", "profile_use", "select a profile", config)
    sub.add_argument("name")
    sub.add_argument("--service", help="select it for this server only")
    sub = add(profiles, "unset-server", "profile_unset_server", "remove a server override", config)
    sub.add_argument("service")

    sub = add(commands, "status", "status", "list collection generations", qdrant, config)
    sub.add_argument("logical_name", nargs="?")
    sub = add(commands, "plan", "plan", "inspect a migration", qdrant, config, select)
    sub.add_argument("logical_name")
    sub.add_argument(
        "--no-preflight",
        action="store_true",
        help="do not contact the embedding backend; needs a configured dimension",
    )
    sub = add(commands, "migrate", "migrate", "re-embed and publish", qdrant, config, select)
    sub.add_argument("logical_name")
    sub.add_argument("--no-resume", action="store_true", help="ignore an interrupted build")
    sub.add_argument("--build-only", action="store_true", help="build without publishing")
    sub.add_argument(
        "--batch-points",
        type=_integer(1),
        metavar="N",
        help="sources embedded together; default: batch size times concurrency",
    )
    sub.add_argument(
        "--allow-rollback", action="store_true", help="allow returning to a superseded model"
    )
    sub = add(
        commands, "rollback", "rollback", "publish a retained generation", qdrant, config, select
    )
    sub.add_argument("logical_name")
    sub.add_argument("--target", metavar="COLLECTION", help="default: the previous generation")
    sub = add(commands, "prune", "prune", "delete unneeded generations", qdrant, apply)
    sub.add_argument("logical_name", nargs="?")
    sub.add_argument("--keep", type=_integer(0), default=1, metavar="N", help="default: 1")
    sub.add_argument(
        "--include-building", action="store_true", help="also delete interrupted builds"
    )

    cache = commands.add_parser(
        "cache", help="inspect or purge the embedding cache", parents=[output]
    )
    caches = cache.add_subparsers(dest="subcommand", required=True)
    add(caches, "stats", "cache_stats", "count cached embeddings", directory)
    sub = add(caches, "purge", "cache_purge", "delete cached embeddings", directory, apply)
    which = sub.add_mutually_exclusive_group(required=True)
    which.add_argument("--namespace", metavar="NS", help="'' selects untagged entries")
    which.add_argument("--all", action="store_true")

    media = commands.add_parser("media", help="manage stored media", parents=[output])
    medias = media.add_subparsers(dest="subcommand", required=True)
    sub = add(medias, "gc", "media_gc", "delete media no collection references", qdrant, apply)
    sub.add_argument(
        "--days", type=_days, default=7.0, metavar="N", help="minimum blob age; default: 7"
    )
    sub.add_argument("--data-dir", type=Path, metavar="PATH", help="shared data directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli(lambda: _main(sys.argv[1:] if argv is None else argv))


def _main(argv: Sequence[str]) -> int:
    args = _parser(argv).parse_args(argv)
    # Loads every backend, so it waits until the arguments are known to be valid.
    from vector_core import cli_commands  # noqa: PLC0415

    command = getattr(cli_commands, args.run)
    try:
        with cli_commands.config_scope(
            getattr(args, "config", None), getattr(args, "profile", None)
        ):
            if inspect.iscoroutinefunction(command):
                return int(asyncio.run(command(args)))
            return int(command(args))
    except KeyboardInterrupt:
        message = "interrupted"
        if args.command == "migrate":
            message += "; a candidate still building is preserved, run migrate again to resume it"
        emit_error("interrupted", message, json_mode=args.json)
        return 130
    except cli_commands.UsageError as error:
        emit_error(error.code, str(error), json_mode=args.json)
        return 2
    except BrokenPipeError:
        raise
    except Exception as error:
        code = cli_commands.error_code(error)
        emit_error(code, str(error) or type(error).__name__, json_mode=args.json)
        return 1


if __name__ == "__main__":
    sys.exit(main())
