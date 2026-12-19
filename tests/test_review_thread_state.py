"""Regression tests for issues found in the staff security/code review."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentflow.runner import ThreadStateError, resume_task, run_task
from agentflow.tools.base import ToolResult
from tests.conftest import StubTools, happy_script, make_deps

COUNT = ToolResult(ok=True, text=json.dumps({"rows": [{"value": 80}]}))


async def approve(_: dict[str, Any]) -> dict[str, Any]:
    return {"approved": True, "note": "ok"}


async def test_rerunning_an_existing_thread_is_rejected_not_double_counted(tmp_path: Path) -> None:
    deps, *_ = make_deps(tmp_path, happy_script(), StubTools({"aggregate": COUNT}))
    first = await run_task(deps, "q", "dup")
    deps2, *_ = make_deps(tmp_path, happy_script(), StubTools({"aggregate": COUNT}))
    with pytest.raises(ThreadStateError, match="already exists"):
        await run_task(deps2, "q", "dup")
    assert first.status == "awaiting_approval"


async def test_resume_unknown_thread_is_a_clear_error(tmp_path: Path) -> None:
    deps, *_ = make_deps(tmp_path, {}, StubTools())
    with pytest.raises(ThreadStateError, match="no such thread"):
        await resume_task(deps, "typo", {"approved": True})


async def test_resume_twice_does_not_write_twice(tmp_path: Path) -> None:
    deps, *_ = make_deps(tmp_path, happy_script(), StubTools({"aggregate": COUNT}))
    await run_task(deps, "q", "twice")
    first = await resume_task(deps, "twice", {"approved": True})
    Path(first.report_path).unlink()
    again = await resume_task(deps, "twice", {"approved": True})
    assert again.status == "done" and not list(deps.settings.output_dir.glob("*.md"))
