import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from vector_core.cli_utils import (
    emit_error,
    emit_json,
    extract_error_info,
    make_error_payload,
    make_list_envelope,
    run_cli,
    sanitize_terminal_text,
    suggest_command,
    warn_truncated,
)
from vector_core.errors import ErrorCode, error_response


@pytest.mark.parametrize(
    "text",
    [
        "\x1b]0;window\x07",
        "\x1b]0;window\x1b\\",
        "\x9b31m",
        "\x1b[2A",
        "\r",
        "\b",
        "\u202e",
        "\x1b[",
        "\x1b",
    ],
)
def test_sanitize_removes_terminal_controls(text: str) -> None:
    assert sanitize_terminal_text("safe" + text) == "safe"


def test_sanitize_preserves_unicode_and_whitespace() -> None:
    text = "é e\u0301 😀 שלום\tline\n"
    assert sanitize_terminal_text(text) == text
    assert sanitize_terminal_text("\ud800") == "�"


def test_emit_json_handles_non_json_values(capsys: pytest.CaptureFixture[str]) -> None:
    emit_json({"\ud800": (float("nan"), [float("inf"), -float("inf"), "\ud800", Path("é")])})
    output = capsys.readouterr().out
    output.encode("utf-8")
    assert json.loads(output) == {"�": [None, [None, None, "�", "é"]]}
    assert '\n  "�"' in output and "é" in output


@pytest.mark.parametrize(
    "error",
    [
        {"error": {"code": "bad", "message": "oops", "details": {"x": 1}}},
        {"error": True, "code": "bad", "message": "oops", "x": 1},
        {"error": "oops", "code": "bad", "x": 1},
        {"error_code": "bad", "message": "oops", "x": 1},
    ],
)
@pytest.mark.parametrize("as_list", [False, True])
def test_extract_error_shapes(error: dict[str, Any], as_list: bool) -> None:
    assert extract_error_info([error] if as_list else error) == ("bad", "oops", {"x": 1})


@pytest.mark.parametrize("as_list", [False, True])
def test_extract_error_response(as_list: bool) -> None:
    result = error_response(ErrorCode.INVALID_INPUT, "oops", {"x": 1})
    assert extract_error_info([result] if as_list else result) == (
        "invalid_input",
        "oops",
        {"x": 1},
    )


@pytest.mark.parametrize(
    "result",
    [
        {},
        {"error": None},
        {"error": ""},
        {"error": False, "error_code": "none"},
        {"error_code": ""},
        {"ok": True},
        [{"error": "a"}, {"error": "b"}],
    ],
)
def test_extract_error_ignores_non_errors(result: object) -> None:
    assert extract_error_info(result) is None


def test_error_payload() -> None:
    assert make_error_payload("bad", "oops", details={"x": 1}) == {
        "error": {"code": "bad", "message": "oops", "details": {"x": 1}}
    }


def test_list_envelope() -> None:
    assert make_list_envelope([1], truncated=True, notes=["more"], total=2) == {
        "results": [1],
        "truncated": True,
        "notes": ["more"],
        "total": 2,
    }


def test_emit_error_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    emit_error("bad", "\x1b[31moops")
    assert capsys.readouterr().err == "Error: oops\n"
    emit_error("bad", "oops", json_mode=True)
    assert json.loads(capsys.readouterr().out) == make_error_payload("bad", "oops")


def test_warn_truncated(capsys: pytest.CaptureFixture[str]) -> None:
    warn_truncated(3, "items", hint="more")
    assert capsys.readouterr().err == "Note: showing only the first 3 items; more\n"


def test_suggest_command_preserves_spelling() -> None:
    assert suggest_command("sErCh", ["Search", "list"]) == "Search"
    assert suggest_command("xyz", ["search"]) is None


def test_run_cli_status() -> None:
    assert run_cli(lambda: None) == 0
    assert run_cli(lambda: 7) == 7


@pytest.mark.parametrize("exception", [KeyboardInterrupt(), SystemExit(2), ValueError("bad")])
def test_run_cli_exception_handling(exception: BaseException) -> None:
    def fail() -> None:
        raise exception

    if isinstance(exception, KeyboardInterrupt):
        assert run_cli(fail) == 130
    else:
        with pytest.raises(type(exception)):
            run_cli(fail)


@pytest.mark.parametrize(
    "action", ["print('x' * 1000000)", "print('small')", "(_ for _ in ()).throw(BrokenPipeError())"]
)
def test_broken_pipe_exits_cleanly(action: str) -> None:
    code = (
        "from vector_core.cli_utils import run_cli; import sys; "
        f"sys.exit(run_cli(lambda: {action}))"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert process.stdout is not None
    process.stdout.close()
    _, stderr = process.communicate()
    assert process.returncode == 0
    assert stderr == b""


def test_a_command_hardly_looks_for_garbage() -> None:
    code = (
        "import atexit, gc, sys; from vector_core.cli_utils import run_cli; "
        "atexit.register(lambda: print(gc.get_freeze_count() > 1000)); "  # runs last
        "sys.exit(run_cli(lambda: print(gc.isenabled(), gc.get_threshold()[0] > 50_000)))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout == "True True\nTrue\n"


def test_module_imports_in_isolated_interpreter() -> None:
    path = Path(__file__).resolve().parents[1] / "src/vector_core/cli_utils.py"
    code = (
        "import runpy, sys; runpy.run_path(sys.argv[1]); "
        "assert not any(x in sys.modules for x in ('vector_core', 'httpx', 'numpy'))"
    )
    subprocess.run([sys.executable, "-I", "-S", "-c", code, os.fspath(path)], check=True)
