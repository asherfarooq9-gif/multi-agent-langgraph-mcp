"""Local (non-MCP) read-only tool: knowledge-base search, plus a router that merges tool clients."""

from __future__ import annotations

import json
from typing import Any

from agentflow.kb import KnowledgeBase
from agentflow.tools.base import ToolClient, ToolResult, ToolSpec

KB_SEARCH = ToolSpec(
    name="kb_search",
    description="Search the local knowledge base (policies, strategy docs). Returns top snippets.",
    input_schema={
        "type": "object",
        "properties": {"query": {"type": "string"}, "k": {"type": "integer", "minimum": 1, "maximum": 5}},
        "required": ["query"],
    },
)


class LocalTools:
    def __init__(self, kb: KnowledgeBase) -> None:
        self._kb = kb

    async def list_tools(self) -> list[ToolSpec]:
        return [KB_SEARCH]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if name != KB_SEARCH.name:
            return ToolResult(ok=False, text=f"unknown tool {name!r}")
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(ok=False, text="query must be a non-empty string")
        k = arguments.get("k", 3)
        hits = self._kb.search(query, k if isinstance(k, int) else 3)
        return ToolResult(ok=True, text=json.dumps([h.__dict__ for h in hits]))


class CompositeTools:
    """Routes each call to the client that advertised the tool name."""

    def __init__(self, clients: list[ToolClient]) -> None:
        self._clients = clients
        self._owner: dict[str, ToolClient] = {}

    async def list_tools(self) -> list[ToolSpec]:
        specs: list[ToolSpec] = []
        for client in self._clients:
            for spec in await client.list_tools():
                self._owner[spec.name] = client
                specs.append(spec)
        return specs

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if not self._owner:
            await self.list_tools()
        client = self._owner.get(name)
        if client is None:
            return ToolResult(ok=False, text=f"unknown tool {name!r}")
        return await client.call_tool(name, arguments)
