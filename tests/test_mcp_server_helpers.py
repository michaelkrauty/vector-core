import json
from enum import StrEnum
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.server import MCPServer
from pydantic import BaseModel

from vector_core.mcp import mcp_error_result, strip_tool_schema_titles, wrap_mcp_error_envelope


class Choice(StrEnum):
    title = "title"
    other = "other"


class Nested(BaseModel):
    properties: str = "title"
    items: list[str] = ["title"]
    choice: Choice = Choice.title
    metadata: dict[str, str] = {"title": "title"}


class Output(BaseModel):
    value: str


def typed_tool(title: str) -> Output:
    """A typed tool."""
    if title == "error":
        return {"error": True, "code": "bad", "message": "oops"}  # type: ignore[return-value]
    return Output(value=title)


@pytest.fixture
def connected() -> tuple[MCPServer, Client]:
    server = MCPServer("test")
    server.add_tool(typed_tool, name="plain")
    server.add_tool(wrap_mcp_error_envelope(typed_tool), name="wrapped")

    @server.tool()
    @wrap_mcp_error_envelope
    async def async_error() -> object:
        return [{"error": "oops", "code": "bad"}]

    @server.tool()
    @wrap_mcp_error_envelope
    def ordinary() -> object:
        return [{"value": "one"}, {"value": "two"}]

    @server.tool()
    def explicit() -> object:
        return mcp_error_result("bad", "oops", details={"item": 1})

    @server.tool()
    def nested(title: Nested, items: list[Nested], properties: Nested | None = None) -> Nested:
        return title

    return server, Client(server)


async def test_wrapped_typed_tool_preserves_schema_and_returns_errors(
    connected: tuple[MCPServer, Client],
) -> None:
    _, client = connected
    async with client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        plain, wrapped = tools["plain"], tools["wrapped"]
        assert wrapped.description == plain.description == "A typed tool."
        assert wrapped.input_schema == plain.input_schema
        assert wrapped.output_schema == plain.output_schema
        error = await client.call_tool("wrapped", {"title": "error"})
        assert error.is_error
        assert error.structured_content == {"error": {"code": "bad", "message": "oops"}}
        success = await client.call_tool("wrapped", {"title": "ok"})
        assert not success.is_error
        assert success.structured_content == {"value": "ok"}


async def test_wrapped_async_list_error(connected: tuple[MCPServer, Client]) -> None:
    _, client = connected
    async with client:
        result = await client.call_tool("async_error")
        assert result.is_error
        assert result.structured_content == {"error": {"code": "bad", "message": "oops"}}


async def test_wrapped_list_of_results_is_unchanged(connected: tuple[MCPServer, Client]) -> None:
    _, client = connected
    async with client:
        result = await client.call_tool("ordinary")
        assert not result.is_error
        assert result.structured_content is None
        assert [block.text for block in result.content] == ['{"value":"one"}', '{"value":"two"}']


async def test_explicit_error_result(connected: tuple[MCPServer, Client]) -> None:
    _, client = connected
    async with client:
        result = await client.call_tool("explicit")
        assert result.is_error
        assert result.structured_content == {
            "error": {"code": "bad", "message": "oops", "details": {"item": 1}}
        }
        assert '"code": "bad"' in result.content[0].text


def test_error_result_is_valid_json_for_any_details() -> None:
    result = mcp_error_result("bad", "oops", details={"score": float("nan"), "path": Path("a")})
    assert json.loads(result.content[0].text) == result.structured_content
    assert result.structured_content["error"]["details"] == {"score": None, "path": "a"}


def assert_no_schema_titles(schema: Any) -> None:
    if isinstance(schema, list):
        for value in schema:
            assert_no_schema_titles(value)
    elif isinstance(schema, dict):
        assert "title" not in schema
        for key, value in schema.items():
            if key in {"properties", "$defs"}:
                for child in value.values():
                    assert_no_schema_titles(child)
            elif key in {"items", "anyOf", "allOf", "oneOf"}:
                assert_no_schema_titles(value)


async def test_strip_schema_titles_preserves_property_names_and_defaults(
    connected: tuple[MCPServer, Client],
) -> None:
    server, client = connected
    async with client:
        strip_tool_schema_titles(server)
        tools = {tool.name: tool for tool in (await client.list_tools(cache_mode="bypass")).tools}
        schema = tools["nested"].input_schema
        assert_no_schema_titles(schema)
        assert_no_schema_titles(tools["nested"].output_schema)
        assert set(schema["properties"]) == {"title", "items", "properties"}
        model = schema["$defs"]["Nested"]
        assert model["properties"]["properties"]["default"] == "title"
        assert model["properties"]["items"]["default"] == ["title"]
        assert model["properties"]["metadata"]["default"] == {"title": "title"}
        assert schema["$defs"]["Choice"]["enum"] == ["title", "other"]
        result = await client.call_tool("nested", {"title": {"properties": "hello"}, "items": []})
        assert not result.is_error
        assert result.structured_content["properties"] == "hello"
