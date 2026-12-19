"""Regression tests for issues found in the staff security/code review."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentflow.budget import BudgetExceeded, BudgetTracker, Limits
from agentflow.runner import run_task
from agentflow.tools.base import ToolResult
from tests.conftest import StubTools, happy_script, make_deps

COUNT = ToolResult(ok=True, text=json.dumps({"rows": [{"value": 80}]}))


async def approve(_: dict[str, Any]) -> dict[str, Any]:
    return {"approved": True, "note": "ok"}


def test_tool_call_cap_allows_exactly_cap_calls_then_later_model_calls() -> None:
    t = BudgetTracker(Limits(max_steps=9, max_tool_calls=2, max_total_tokens=10**6, max_cost_usd=1.0), None)
    t.charge_tool()
    t.charge_tool()
    t.check()  # using exactly the cap must not block the model call that follows
    with pytest.raises(BudgetExceeded) as e:
        t.charge_tool()
    assert e.value.metric == "tool_calls"


async def test_run_using_exactly_max_tool_calls_completes(tmp_path: Path) -> None:
    deps, *_ = make_deps(tmp_path, happy_script(), StubTools({"aggregate": COUNT}), max_tool_calls=1)
    res = await run_task(deps, "q", "exact", approve)
    assert res.status == "done"
