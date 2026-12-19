"""`--trace` / AGENTFLOW_TRACE=1 prints JSON trace events to stderr, and only events (no tool output)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentflow import cli


@pytest.fixture(autouse=True)
def _paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTFLOW_DB_PATH", str(tmp_path / "s.db"))
    monkeypatch.setenv("AGENTFLOW_CHECKPOINT_PATH", str(tmp_path / "c.sqlite"))
    monkeypatch.setenv("AGENTFLOW_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("AGENTFLOW_CHECKPOINT_KEY_PATH", str(tmp_path / "ck.key"))
    monkeypatch.delenv("AGENTFLOW_TRACE", raising=False)


def _events(err: str) -> list[dict[str, object]]:
    lines = [ln for ln in err.splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines]


def test_no_trace_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["run", "--auto-approve", "--thread-id", "q1"]) == 0
    assert "node_start" not in capsys.readouterr().err


@pytest.mark.parametrize("via_env", [False, True])
def test_trace_prints_json_events_to_stderr(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, via_env: bool
) -> None:
    argv = ["run", "--auto-approve", "--thread-id", "t1"]
    if via_env:
        monkeypatch.setenv("AGENTFLOW_TRACE", "1")
    else:
        argv.append("--trace")
    assert cli.main(argv) == 0
    out, err = capsys.readouterr()
    events = _events(err)
    names = {e["event"] for e in events}
    assert {"node_start", "llm_call", "tool_call", "approval", "side_effect"} <= names
    assert json.loads(out)["status"] == "done"  # stdout is still just the result JSON


def test_trace_carries_no_secrets_or_tool_output(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["run", "--auto-approve", "--trace", "--thread-id", "t2"]) == 0
    err = capsys.readouterr().err
    assert "FAKE-NOT-A-REAL-SECRET" not in err
    assert "<untrusted" not in err  # fenced tool output never reaches the trace
    for e in _events(err):
        assert "text" not in e and "output" not in e and "body" not in e


def test_trace_handler_is_removed_after_main(capsys: pytest.CaptureFixture[str]) -> None:
    import logging

    cli.main(["run", "--auto-approve", "--trace", "--thread-id", "t3"])
    assert logging.getLogger("agentflow.trace").handlers == []
