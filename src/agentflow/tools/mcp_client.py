"""MCP client: spawns the bundled server over stdio and exposes its tools to the agent graph."""

from __future__ import annotations

import sys
from contextlib import AsyncExitStack
from pathlib import Path
from types import TracebackType
from typing import Any

from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp_types import TextContent

from agentflow.tools.base import ToolResult, ToolSpec


def server_params(db_path: Path, max_rows: int) -> StdioServerParameters:
    """Run the server with the same interpreter; DB path/limits are passed via env, not shell strings."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "agentflow.mcp_server"],
        env={"AGENTFLOW_MCP_DB_PATH": str(db_path), "AGENTFLOW_MCP_MAX_ROWS": str(max_rows)},
    )


class McpToolClient:
    """Async context manager; enter and exit must happen in the same task (anyio requirement)."""

    def __init__(self, params: StdioServerParameters, *, call_timeout_s: float = 10.0) -> None:
        self._params = params
        self._timeout = call_timeout_s
        self._stack = AsyncExitStack()
        self._session: ClientSession | None = None

    async def __aenter__(self) -> McpToolClient:
        read, write = await self._stack.enter_async_context(stdio_client(self._params))
        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        self._session = session
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self._stack.aclose()

    def _require(self) -> ClientSession:
        if self._session is None:
            raise RuntimeError("McpToolClient used outside its async context")
        return self._session

    async def list_tools(self) -> list[ToolSpec]:
        result = await self._require().list_tools()
        return [
            ToolSpec(name=t.name, description=t.description or "", input_schema=t.input_schema) for t in result.tools
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        result = await self._require().call_tool(name, arguments, read_timeout_seconds=self._timeout)
        text = "\n".join(c.text for c in result.content if isinstance(c, TextContent))
        return ToolResult(ok=not result.is_error, text=text)
