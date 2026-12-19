"""Regression tests for issues found in the staff security/code review."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentflow.runner import run_task
from agentflow.security import wrap_untrusted
from agentflow.tools.base import ToolResult
from tests.conftest import StubTools, final, happy_script, make_deps

COUNT = ToolResult(ok=True, text=json.dumps({"rows": [{"value": 80}]}))


async def approve(_: dict[str, Any]) -> dict[str, Any]:
    return {"approved": True, "note": "ok"}


async def test_later_worker_results_are_not_silently_truncated(tmp_path: Path) -> None:
    long_a, long_b = "A" * 3900, "B" * 3900
    script = happy_script(
        planner=[json.dumps({"steps": [{"worker": "analyst", "instruction": "x"}] * 2})],
        analyst=[final(long_a), final(long_b + " LASTMARK")],
    )
    deps, model, *_ = make_deps(tmp_path, script, StubTools())
    res = await run_task(deps, "q", "trunc", approve)
    assert res.status == "done"
    writer_prompt = next(c for c in model.calls if c.purpose == "writer").messages[0].content
    assert "LASTMARK" in writer_prompt


def test_wrap_untrusted_limit_override() -> None:
    assert "[truncated]" in wrap_untrusted("s", "x" * 50, limit=10)
    assert "[truncated]" not in wrap_untrusted("s", "x" * 50, limit=100)
