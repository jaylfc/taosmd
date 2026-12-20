"""A tool's deliberate refusal reaches the MCP client with its reason; an
unexpected error does not. Runs against whichever mcp major is installed."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("mcp")

from taosmd import mcp_server  # noqa: E402
from taosmd.agents import AgentNotFoundError  # noqa: E402


def _server():
    cls, backend = mcp_server._require_mcp_server()
    return mcp_server._MCPServer(cls("t"), backend)


def _error(server, name="probe"):
    with pytest.raises(Exception) as exc:
        asyncio.run(server.call_tool(name, {"n": 1}))
    return str(exc.value)


@pytest.mark.parametrize("raised, text", [
    (ValueError("n must be <= 7"), "n must be <= 7"),
    (AgentNotFoundError("no agent named 'x'"), ": no agent named 'x'"),
])
@pytest.mark.parametrize("is_async", [True, False])
def test_refusal_text_reaches_the_client(raised, text, is_async):
    server = _server()
    if is_async:
        @server.tool()
        async def probe(n: int) -> dict:
            raise raised
    else:
        @server.tool()
        def probe(n: int) -> dict:
            raise raised
    assert text in _error(server)


def test_unexpected_error_text_stays_on_the_server():
    server = _server()
    if server._backend != "2":
        pytest.skip("mcp 1.x sends every error's text")

    @server.tool()
    async def probe(n: int) -> dict:
        raise RuntimeError("private path /srv/x")

    assert "private path" not in _error(server)


def test_wrapped_tool_keeps_its_schema():
    server = _server()

    @server.tool()
    async def probe(n: int, label: str = "a") -> dict:
        """Docs for the model."""
        return {"n": n, "label": label}

    tool, = asyncio.run(server.list_tools())
    schema = getattr(tool, "input_schema", None) or tool.inputSchema
    assert tool.name == "probe" and tool.description == "Docs for the model."
    assert set(schema["properties"]) == {"n", "label"} and schema["required"] == ["n"]
