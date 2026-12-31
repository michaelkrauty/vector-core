"""Conventions shared by the command line interfaces built on vector-core.

Results go to stdout and everything else to stderr, except that a command run in
JSON mode reports its errors on stdout too, as ``{"error": {"code", "message"}}``.

This module uses only the standard library, so a command can parse its arguments
and answer ``--help`` before it imports a backend.
"""

import atexit
import gc
import json
import math
import os
import re
import sys
from collections.abc import Callable, Iterable
from typing import Any

# Escape sequences: strings such as window titles, control sequences such as colors,
# and short escapes
_ESCAPES = re.compile(
    r"(?:\x1b[\]PX^_]|[\x9d\x90\x98\x9e\x9f])[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)"
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
    r"|\x1b[ -/]*[0-~]"
)
# Control characters other than tab and newline, and those that reorder text
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_SURROGATES = re.compile(r"[\ud800-\udfff]")


def handle_broken_pipe() -> None:
    """Point stdout at the null device after its reader has gone, as with ``| head``.

    Otherwise the interpreter fails again when it flushes stdout on exit.
    """
    try:
        descriptor = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(descriptor, sys.stdout.fileno())
        finally:
            os.close(descriptor)
    except (AttributeError, OSError, ValueError):
        pass  # stdout is closed or replaced by an object without a descriptor


def run_cli(main_fn: Callable[[], int | None]) -> int:
    """Run a command and return its exit status: ``sys.exit(run_cli(main))``.

    A closed stdout ends the command quietly with 0, and an interrupt with 130.
    """
    # Most commands end before they have garbage to speak of. To look for it while they load
    # their modules, and once more in all of these at the end, takes a third of their time.
    gc.set_threshold(100_000)
    atexit.register(gc.freeze)
    try:
        try:
            status = main_fn() or 0
        except SystemExit:  # argparse, after it printed the help
            _flush_stdout()
            raise
        _flush_stdout()
        return status
    except BrokenPipeError:
        handle_broken_pipe()
        return 0
    except KeyboardInterrupt:
        return 130


def _flush_stdout() -> None:
    if sys.stdout is not None:
        sys.stdout.flush()


def sanitize_terminal_text(text: str) -> str:
    """Remove escape sequences and control characters from untrusted text.

    Newlines and tabs stay, and undecodable bytes in file names (lone
    surrogates) become replacement characters.
    """
    return _SURROGATES.sub("\ufffd", _CONTROLS.sub("", _ESCAPES.sub("", text)))


def _json_safe(value: Any) -> Any:
    """Replace what JSON or UTF-8 cannot represent: NaN, infinities and lone surrogates."""
    if isinstance(value, str):
        return _SURROGATES.sub("\ufffd", value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {_json_safe(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _dump_json(data: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        _json_safe(data),
        indent=indent,
        ensure_ascii=False,
        allow_nan=False,
        default=lambda value: _json_safe(str(value)),
    )


def emit_json(data: Any) -> None:
    """Print a value to stdout as JSON; types JSON lacks, such as paths, become strings."""
    print(_dump_json(data, indent=2))


def make_error_payload(
    code: str, message: str, *, details: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Build the canonical error object, ``{"error": {"code", "message", "details"?}}``."""
    error: dict[str, Any] = {"code": code, "message": message}
    if details:
        error["details"] = details
    return {"error": error}


def emit_error(
    code: str, message: str, *, json_mode: bool = False, details: dict[str, Any] | None = None
) -> None:
    """Report an error: its payload on stdout in JSON mode, else ``Error: message`` on stderr."""
    if json_mode:
        emit_json(make_error_payload(code, message, details=details))
    else:
        print(f"Error: {sanitize_terminal_text(message)}", file=sys.stderr, flush=True)


def extract_error_info(obj: Any) -> tuple[str, str, dict[str, Any] | None] | None:
    """Return the code, message and details of an error result, or None for any other result.

    Recognizes the canonical payload, ``{"error": True, "code", "message"}``,
    ``{"error": "message"}`` and ``vector_core.errors.error_response()``, each also
    as the only item of a list. Further fields of an error are kept in the details.
    """
    if isinstance(obj, (list, tuple)) and len(obj) == 1:
        obj = obj[0]
    if not isinstance(obj, dict):
        return None
    error = obj.get("error")
    legacy_code = obj.get("error_code")
    fields = dict(obj)
    if isinstance(error, dict):
        fields = {**fields, **error}
    elif isinstance(error, str) and error:
        fields.setdefault("message", error)
    elif error is not True and not (error is None and legacy_code and isinstance(legacy_code, str)):
        return None
    fields.pop("error", None)
    fields.pop("error_code", None)
    code = fields.pop("code", None) or legacy_code or "error"
    message = fields.pop("message", None) or "Unknown error"
    details = fields.pop("details", None)
    if isinstance(details, dict):
        fields.update(details)
    elif details:
        fields["details"] = details
    return str(getattr(code, "value", code)), str(message), fields or None


def make_list_envelope(
    results: list[Any], *, truncated: bool = False, notes: list[str] | None = None, **extra: Any
) -> dict[str, Any]:
    """Wrap a result list, so that an incomplete one says so."""
    return {"results": results, "truncated": truncated, "notes": list(notes or []), **extra}


def warn_truncated(shown: int, noun: str = "results", *, hint: str | None = None) -> None:
    """Tell a reader on stderr that more was found than is shown."""
    message = f"Note: showing only the first {shown} {noun}"
    if hint:
        message += f"; {hint}"
    print(sanitize_terminal_text(message), file=sys.stderr, flush=True)


def suggest_command(unknown: str, commands: Iterable[str]) -> str | None:
    """Return the command a mistyped name most likely meant, if any is close."""
    from difflib import get_close_matches  # noqa: PLC0415 - only needed after a typo

    by_name = {command.lower(): command for command in commands}
    matches = get_close_matches(unknown.lower(), by_name, n=1)
    return by_name[matches[0]] if matches else None
