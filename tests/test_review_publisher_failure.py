"""Regression tests for issues found in the staff security/code review."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentflow.runner import run_task
from agentflow.tools.base import ToolResult
from tests.conftest import StubTools, happy_script, make_deps

COUNT = ToolResult(ok=True, text=json.dumps({"rows": [{"value": 80}]}))


async def approve(_: dict[str, Any]) -> dict[str, Any]:
    return {"approved": True, "note": "ok"}


async def test_publisher_write_failure_is_a_failed_status_not_a_crash(tmp_path: Path) -> None:
    deps, *_ = make_deps(tmp_path, happy_script(), StubTools({"aggregate": COUNT}))
    deps.settings.output_dir.write_text("a file, so mkdir fails")
    res = await run_task(deps, "q", "ro", approve)
    assert res.status == "failed" and "report" in res.reason.lower()
