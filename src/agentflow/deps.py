"""Dependency bundle injected into every node (model, tools, tracing, limits)."""

from __future__ import annotations

from dataclasses import dataclass, field

from agentflow.budget import Limits
from agentflow.config import Settings
from agentflow.integrity import Sealer
from agentflow.llm.base import LLMProvider
from agentflow.tools.base import ToolClient, ToolSpec
from agentflow.tools.side_effects import SideEffectRegistry
from agentflow.tracing import Tracer

# Least privilege: each worker role may only call these tools, whatever the model asks for.
ROLE_TOOLS: dict[str, frozenset[str]] = {
    "researcher": frozenset({"kb_search"}),
    "analyst": frozenset({"list_tables", "query_rows", "aggregate"}),
}


@dataclass
class Deps:
    settings: Settings
    model: LLMProvider
    tools: ToolClient
    tracer: Tracer
    side_effects: SideEffectRegistry
    sealer: Sealer
    tool_specs: dict[str, ToolSpec] = field(default_factory=dict)

    @property
    def limits(self) -> Limits:
        return Limits.from_settings(self.settings)
