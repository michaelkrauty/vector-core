"""MCP server utilities for vector-core.

Provides common functionality for MCP servers built on vector-core. The ``mcp``
package is imported only by the functions that build its types.
"""

import functools
import inspect
import json
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar, cast

from vector_core.cli_utils import _dump_json, extract_error_info, make_error_payload

if TYPE_CHECKING:
    from mcp.server import MCPServer
    from mcp.types import CallToolResult

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

# JSON Schema keywords holding one or more schemas, and those mapping names to schemas
_SCHEMA_KEYWORDS = frozenset(
    {
        *("items", "prefixItems", "contains", "additionalItems", "unevaluatedItems"),
        *("additionalProperties", "unevaluatedProperties", "propertyNames"),
        *("anyOf", "allOf", "oneOf", "not", "if", "then", "else"),
    }
)
_SCHEMA_MAPS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)


class ToolRegistrationError(RuntimeError):
    """Raised when expected tools are not registered."""

    def __init__(self, server_name: str, missing_tools: set[str]):
        self.server_name = server_name
        self.missing_tools = missing_tools
        super().__init__(f"{server_name} is missing expected tools: {sorted(missing_tools)}")


def _get_registered_tool_names(mcp: object) -> set[str] | None:
    """
    Collect the names of the tools registered on an MCPServer instance.

    MCPServer exposes no supported synchronous registry accessor, so the manager
    is discovered defensively: the tool manager's ``list_tools()`` first, then
    the dict layouts used by older releases.

    Returns:
        The registered tool names, or None if the registry could not be read at
        all. An empty set means the registry was read and holds no tools, which
        is a different condition from None and must stay distinguishable.
    """
    try:
        tool_manager = cast(Any, mcp)._tool_manager
    except Exception:
        tool_manager = None

    if tool_manager is not None:
        try:
            list_tools = tool_manager.list_tools
            if callable(list_tools):
                names: set[str] = set()
                for tool in list_tools():
                    name = tool.name
                    if not isinstance(name, str):
                        raise TypeError("Tool name is not a string")
                    names.add(name)
                return names
        except Exception:
            pass

    for owner, attribute in (
        (tool_manager, "tools"),
        (tool_manager, "_tools"),
        (mcp, "_tools"),
    ):
        if owner is None:
            continue
        try:
            tool_store = getattr(owner, attribute)
            return {str(name) for name in tool_store.keys()}
        except Exception:
            continue

    return None


def verify_tools_registered(
    mcp: "MCPServer",
    expected_tools: list[str],
    server_name: str,
) -> None:
    """
    Verify that expected tools are registered with an MCPServer instance.

    This catches silent failures where tool modules fail to import (e.g., due to
    import errors) and the server starts with missing functionality.

    Call this AFTER importing all tool modules:

        from myserver import tools  # Triggers tool registration
        verify_tools_registered(mcp, EXPECTED_TOOLS, "myserver")

    Args:
        mcp: MCPServer instance to check
        expected_tools: List of tool names that should be registered
        server_name: Server name for error messages

    Raises:
        ToolRegistrationError: If any expected tools are missing
    """
    registered = _get_registered_tool_names(mcp)
    if registered is None:
        logger.warning(
            f"Cannot verify tools for {server_name}: "
            "MCPServer tool registry not accessible. "
            "Tool registration verification skipped."
        )
        return

    expected = set(expected_tools)
    missing = expected - registered

    if missing:
        raise ToolRegistrationError(server_name, missing)

    # Also log any unexpected tools (informational only)
    extra = registered - expected
    if extra:
        logger.info(f"{server_name} has additional tools not in expected list: {sorted(extra)}")

    logger.info(f"{server_name} tool verification passed: {len(registered)} tools registered")


def log_registered_tools(mcp: "MCPServer", server_name: str) -> list[str]:
    """
    Log all registered tools for debugging.

    Args:
        mcp: MCPServer instance
        server_name: Server name for log messages

    Returns:
        List of registered tool names
    """
    registered = _get_registered_tool_names(mcp)
    if registered is None:
        logger.warning(f"{server_name}: Cannot access tool list")
        return []

    tools = list(registered)
    logger.info(f"{server_name} registered tools ({len(tools)}): {sorted(tools)}")
    return tools


def mcp_error_result(
    code: str, message: str, *, details: dict[str, Any] | None = None
) -> "CallToolResult":
    """
    Build a tool result that clients recognize as a failure.

    A returned error dict is an ordinary, successful result to the protocol.

    Args:
        code: Machine-readable error code
        message: Human-readable error message
        details: Optional additional details

    Returns:
        CallToolResult with is_error set and ``{"error": {"code", "message"}}``
        both as text and as structured content
    """
    from mcp.types import CallToolResult, TextContent  # noqa: PLC0415 - optional dependency

    text = _dump_json(make_error_payload(code, message, details=details))
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structured_content=json.loads(text),
        is_error=True,
    )


def wrap_mcp_error_envelope(fn: F) -> F:
    """
    Decorate a tool so that an error it returns is reported as one.

    Apply it below ``@mcp.tool()``. The tool's signature and docstring stay
    visible to the server, and any result that is not an error is unchanged. See
    ``extract_error_info`` for the error dicts, or lists of one, it recognizes.
    """

    def convert(result: Any) -> Any:
        error = extract_error_info(result)
        if error is None:
            return result
        code, message, details = error
        return mcp_error_result(code, message, details=details)

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def call_async(*args: Any, **kwargs: Any) -> Any:
            return convert(await fn(*args, **kwargs))

        return cast(F, call_async)

    @functools.wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        return convert(fn(*args, **kwargs))

    return cast(F, call)


def strip_tool_schema_titles(mcp: "MCPServer") -> None:
    """
    Remove the titles Pydantic generates from every registered tool's schemas.

    They only repeat field and class names, and cost every client context. A
    parameter that is itself named ``title`` is kept.

    Args:
        mcp: MCPServer instance whose tools are already registered
    """
    try:
        tools = cast(Any, mcp)._tool_manager.list_tools()
    except Exception:
        logger.warning("Cannot access the tool registry; tool schemas keep their titles")
        return
    for tool in tools:
        _drop_titles(tool.parameters)
        _drop_titles(getattr(tool, "output_schema", None))


def _drop_titles(schema: Any) -> None:
    """Delete title annotations in place, descending only into nested schemas."""
    if isinstance(schema, list):
        for item in schema:
            _drop_titles(item)
    elif isinstance(schema, dict):
        schema.pop("title", None)
        for keyword, value in schema.items():
            if keyword in _SCHEMA_KEYWORDS:
                _drop_titles(value)
            elif keyword in _SCHEMA_MAPS and isinstance(value, dict):
                _drop_titles(list(value.values()))
