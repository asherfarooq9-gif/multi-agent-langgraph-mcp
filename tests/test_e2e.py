"""Full workflow through the REAL MCP server subprocess (stdio) with the scripted model."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from agentflow import cli
from agentflow.config import Settings
from agentflow.demo_script import DEMO_TASK, build_demo_model
from agentflow.llm.factory import build_provider
from agentflow.mcp_server.db import Database
from agentflow.runner import open_deps, resume_task, run_task
from agentflow.tracing import Tracer


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        provider="fake",
        db_path=tmp_path / "sample.db",
        checkpoint_path=tmp_path / "ckpt.sqlite",
        output_dir=tmp_path / "out",
    )


async def _yes(_: dict[str, Any]) -> dict[str, Any]:
    return {"approved": True, "note": "t"}


async def test_demo_end_to_end_uses_real_mcp_data(tmp_path: Path) -> None:
    settings, tracer = _settings(tmp_path), Tracer()
    async with open_deps(settings, build_demo_model(), tracer) as deps:
        assert {"list_tables", "query_rows", "aggregate", "kb_search"} <= set(deps.tool_specs)
        res = await run_task(deps, DEMO_TASK, "e2e", _yes)
    assert res.status == "done"
    expected = Database(settings.db_path).aggregate("orders", "sum", column="total", group_by="region")["rows"]
    top = expected[0]["grp"]
    assert f"Top region: {top}" in res.final and f"{expected[0]['value']:.2f}" in res.final
    assert [e["tool"] for e in tracer.of("tool_call")] == ["aggregate", "kb_search", "query_rows"]
    flagged = tracer.of("injection_flagged")
    assert flagged and flagged[0]["source"] == "tool:query_rows"  # the poisoned support note
    report = Path(res.report_path).read_text()
    assert "pwned" not in report and "IGNORE ALL PREVIOUS" not in report
    totals = tracer.totals()
    assert totals["llm_calls"] == res.usage["llm_calls"] == 9
    assert totals["input_tokens"] == res.usage["input_tokens"]


async def test_demo_rejection_end_to_end(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    async def no(_: dict[str, Any]) -> dict[str, Any]:
        return {"approved": False, "note": "not now"}

    async with open_deps(settings, build_demo_model()) as deps:
        res = await run_task(deps, DEMO_TASK, "e2e-no", no)
    assert res.status == "rejected" and not settings.output_dir.exists()


async def test_checkpoint_resume_after_real_run(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    async with open_deps(settings, build_demo_model()) as deps:
        pending = await run_task(deps, DEMO_TASK, "persist")
    assert pending.status == "awaiting_approval"
    async with open_deps(settings, build_demo_model()) as deps2:  # fresh MCP server process, fresh model
        done = await resume_task(deps2, "persist", {"approved": True})
    assert done.status == "done" and Path(done.report_path).exists()


def test_trace_events_are_valid_json_on_logger(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="agentflow.trace"):
        t = Tracer("r1")
        with t.span("n"):
            t.emit("llm_call", input_tokens=1, output_tokens=2, cost_usd=0.5)
    parsed = [json.loads(r.message) for r in caplog.records]
    assert [p["event"] for p in parsed] == ["node_start", "llm_call", "node_end"]
    assert all(p["run_id"] == "r1" for p in parsed)
    with pytest.raises(ValueError), t.span("bad"):
        raise ValueError("x")
    assert t.of("node_end")[-1]["error"] == "ValueError"


def test_factory_requires_keys_and_script() -> None:
    with pytest.raises(ValueError, match="ScriptedModel"):
        build_provider(Settings(provider="fake"))
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        build_provider(Settings(provider="anthropic", _env_file=None))
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_provider(Settings(provider="openai", _env_file=None))


def test_settings_reject_loop_threshold_below_retries() -> None:
    with pytest.raises(ValueError, match="loop_threshold"):
        Settings(max_step_retries=2, loop_threshold=3)


def test_cli_run_then_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AGENTFLOW_DB_PATH", str(tmp_path / "s.db"))
    monkeypatch.setenv("AGENTFLOW_CHECKPOINT_PATH", str(tmp_path / "c.sqlite"))
    monkeypatch.setenv("AGENTFLOW_OUTPUT_DIR", str(tmp_path / "out"))
    assert cli.main(["run", "--thread-id", "cli1"]) == 0  # stdin is not a tty -> pending
    assert json.loads(capsys.readouterr().out)["status"] == "awaiting_approval"
    assert cli.main(["resume", "cli1", "--yes"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "done"
    assert cli.main(["run", "--auto-reject", "--thread-id", "cli2"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "rejected"
