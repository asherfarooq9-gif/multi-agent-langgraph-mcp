"""Shared test helpers: stub tool client, settings/deps factory, and canned scripted replies."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agentflow.config import Settings
from agentflow.deps import Deps
from agentflow.integrity import Sealer
from agentflow.llm.fake import ScriptedModel, ScriptItem
from agentflow.mcp_server.seed import create_sample_db
from agentflow.tools.base import ToolResult, ToolSpec
from agentflow.tools.side_effects import SideEffectRegistry
from agentflow.tracing import Tracer

Handler = ToolResult | Exception | Callable[[dict[str, Any]], Any]

SPECS = [
    ToolSpec(name=n, description=n, input_schema={"type": "object"})
    for n in ("list_tables", "query_rows", "aggregate", "kb_search")
]


class StubTools:
    """Programmable ToolClient: map tool name -> result / exception / async callable."""

    def __init__(self, handlers: dict[str, Handler] | None = None) -> None:
        self.handlers = handlers or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[ToolSpec]:
        return SPECS

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        self.calls.append((name, arguments))
        h = self.handlers.get(name, ToolResult(ok=True, text="{}"))
        if isinstance(h, Exception):
            raise h
        if callable(h):
            out = h(arguments)
            if asyncio.iscoroutine(out):
                out = await out
            return out  # type: ignore[no-any-return]
        return h


def make_deps(
    tmp_path: Path, script: dict[str, list[ScriptItem]], tools: StubTools | None = None, **overrides: Any
) -> tuple[Deps, ScriptedModel, StubTools, Tracer]:
    settings = Settings(
        provider="fake",
        db_path=tmp_path / "s.db",
        checkpoint_path=tmp_path / "ckpt.sqlite",
        output_dir=tmp_path / "out",
        tool_timeout_s=overrides.pop("tool_timeout_s", 0.2),
        **overrides,
    )
    model = ScriptedModel(script, price_in_per_mtok=overrides.get("_pi", 1.0))
    tools = tools or StubTools()
    tracer = Tracer()
    deps = Deps(
        settings=settings,
        model=model,
        tools=tools,
        tracer=tracer,
        side_effects=SideEffectRegistry(settings.output_dir),
        sealer=Sealer.from_settings(settings),
        tool_specs={s.name: s for s in SPECS},
    )
    return deps, model, tools, tracer


def plan(*workers: str) -> str:
    return json.dumps({"steps": [{"worker": w, "instruction": f"do {w} work"} for w in workers]})


def final(answer: str) -> str:
    return json.dumps({"action": "final", "answer": answer})


def tool(name: str, **args: Any) -> str:
    return json.dumps({"action": "tool", "tool": name, "args": args})


APPROVE = json.dumps({"verdict": "approve", "feedback": ""})


def happy_script(**extra: list[ScriptItem]) -> dict[str, list[ScriptItem]]:
    """A 1-step analyst plan that completes and is approved."""
    base: dict[str, list[ScriptItem]] = {
        "planner": [plan("analyst")],
        "analyst": [tool("aggregate", table="orders", metric="count"), final("There are 80 orders.")],
        "writer": ["Briefing: 80 orders."],
        "reviewer": [APPROVE],
    }
    base.update(extra)
    return base


@pytest.fixture(autouse=True)
def _isolated_checkpoint_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never touch the real ~/.config: each test gets its own generated key file."""
    monkeypatch.delenv("AGENTFLOW_CHECKPOINT_KEY", raising=False)
    monkeypatch.setenv("AGENTFLOW_CHECKPOINT_KEY_PATH", str(tmp_path / "keys" / "checkpoint.key"))


@pytest.fixture
def sample_db(tmp_path: Path) -> Path:
    path = tmp_path / "sample.db"
    create_sample_db(path)
    return path
