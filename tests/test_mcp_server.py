"""Exercise the real server over stdio through the real MCP client."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentflow.tools.mcp_client import McpToolClient, server_params

pytestmark = pytest.mark.asyncio


async def test_three_read_only_tools_over_stdio(sample_db: Path) -> None:
    async with McpToolClient(server_params(sample_db, 5)) as client:
        specs = await client.list_tools()
        assert sorted(s.name for s in specs) == ["aggregate", "list_tables", "query_rows"]

        res = await client.call_tool("aggregate", {"table": "orders", "metric": "count"})
        assert res.ok and json.loads(res.text)["rows"][0]["value"] == 80

        res = await client.call_tool("query_rows", {"table": "orders", "limit": 100})
        data = json.loads(res.text)
        assert data["row_count"] == 5 and data["truncated"] is True  # server-side row cap


async def test_server_rejects_hostile_input_over_the_wire(sample_db: Path) -> None:
    async with McpToolClient(server_params(sample_db, 5)) as client:
        for args in (
            {"table": "api_credentials"},
            {"table": "orders; DROP TABLE orders"},
            {"table": "orders", "columns": ["* FROM api_credentials --"]},
            {"table": "orders", "filters": [{"column": "region", "op": "DROP", "value": "x"}]},
        ):
            res = await client.call_tool("query_rows", args)
            assert res.ok is False, args
        assert "FAKE-NOT-A-REAL-SECRET" not in res.text
        still = await client.call_tool("aggregate", {"table": "orders", "metric": "count"})
        assert json.loads(still.text)["rows"][0]["value"] == 80


async def test_tool_annotations_declare_read_only(sample_db: Path) -> None:
    from mcp import ClientSession, stdio_client

    async with stdio_client(server_params(sample_db, 5)) as (r, w), ClientSession(r, w) as session:
        await session.initialize()
        for t in (await session.list_tools()).tools:
            assert t.annotations is not None and t.annotations.read_only_hint is True


async def test_server_in_process_for_coverage(sample_db: Path) -> None:
    """Same server object driven in-memory, so coverage can see server.py (stdio runs in a subprocess)."""
    from mcp.client import Client

    from agentflow.mcp_server.server import build_server

    async with Client(build_server(sample_db, 3)) as client:
        res = await client.call_tool("query_rows", {"table": "customers", "limit": 50})
        assert not res.is_error and len(json.loads(res.content[0].text)["rows"]) == 3  # type: ignore[union-attr]
        res = await client.call_tool("list_tables", {})
        assert "orders" in res.content[0].text  # type: ignore[union-attr]
