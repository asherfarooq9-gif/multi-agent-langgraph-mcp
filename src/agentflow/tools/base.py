"""Tool client protocol shared by the MCP client, local tools and test doubles."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


class ToolResult(BaseModel):
    """`ok=False` is a *logical* error (bad arguments, rejected table): the model can react to it.
    Infrastructure failures (timeout, dead server) are exceptions instead."""

    ok: bool
    text: str


class ToolUnavailable(Exception):
    """Infrastructure failure after retries: the step fails rather than the model 'fixing' it."""


class ToolClient(Protocol):
    async def list_tools(self) -> list[ToolSpec]: ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult: ...
