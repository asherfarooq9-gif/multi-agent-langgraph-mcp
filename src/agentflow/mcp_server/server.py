"""MCP server exposing three read-only tools. Transport: stdio (spawned by the agent's MCP client)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations

from agentflow.mcp_server.db import Database, Filter

_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)


def build_server(db_path: Path, max_rows: int = 50) -> MCPServer:
    """Create the server. `Database` raises early if the allow-list and schema disagree."""
    db = Database(db_path, max_rows=max_rows)
    server = MCPServer("agentflow-sample-data")

    @server.tool(annotations=_READ_ONLY)
    def list_tables() -> dict[str, Any]:
        """List the queryable tables, their columns and column kinds, and the row limit."""
        return db.list_tables()

    @server.tool(annotations=_READ_ONLY)
    def query_rows(
        table: str,
        columns: list[str] | None = None,
        filters: list[Filter] | None = None,
        order_by: str | None = None,
        descending: bool = False,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Select rows from an allow-listed table. Filters are ANDed; values are bound parameters."""
        return db.query_rows(table, columns, filters, order_by, descending, limit)

    @server.tool(annotations=_READ_ONLY)
    def aggregate(
        table: str,
        metric: Literal["count", "sum", "avg", "min", "max"],
        column: str | None = None,
        group_by: str | None = None,
        filters: list[Filter] | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Compute count/sum/avg/min/max over an allow-listed table, optionally grouped by a column."""
        return db.aggregate(table, metric, column, group_by, filters, limit)

    return server


def main() -> None:
    """Entry point: DB path and row cap come from env so the client can configure the subprocess."""
    # Never create the DB here: a read-only server must fail on a wrong path, not seed a new one.
    path = Path(os.environ.get("AGENTFLOW_MCP_DB_PATH", "data/sample.db"))
    max_rows = int(os.environ.get("AGENTFLOW_MCP_MAX_ROWS", "50"))
    build_server(path, max_rows).run("stdio")
