"""`agentflow resume` must show the pending request and get explicit confirmation; otherwise it fails closed."""

from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path

import pytest

from agentflow import cli
from tests.test_approval_integrity import tamper_latest_checkpoint


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTFLOW_DB_PATH", str(tmp_path / "s.db"))
    monkeypatch.setenv("AGENTFLOW_CHECKPOINT_PATH", str(tmp_path / "c.sqlite"))
    monkeypatch.setenv("AGENTFLOW_OUTPUT_DIR", str(tmp_path / "out"))


def _pending(capsys: pytest.CaptureFixture[str], thread: str) -> None:
    assert cli.main(["run", "--thread-id", thread]) == 0  # no TTY, no flag => parked at the gate
    assert json.loads(capsys.readouterr().out)["status"] == "awaiting_approval"


def _reports(tmp_path: Path) -> list[Path]:
    out = tmp_path / "out"
    return list(out.glob("*.md")) if out.exists() else []


def test_resume_without_yes_or_tty_fails_closed_and_shows_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _pending(capsys, "r1")
    assert cli.main(["resume", "r1"]) == 2
    err = capsys.readouterr().err
    assert "save_report" in err and "reviewer" in err.lower() and "--yes" in err
    assert _reports(tmp_path) == []


def test_resume_yes_shows_request_then_approves(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _pending(capsys, "r2")
    assert cli.main(["resume", "r2", "--yes"]) == 0
    out, err = capsys.readouterr()
    assert "save_report" in err and "approve" in err.lower()  # request echoed even with --yes
    assert json.loads(out)["status"] == "done" and len(_reports(tmp_path)) == 1


def test_resume_interactive_confirmation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _pending(capsys, "r3")
    _pending(capsys, "r4")

    class Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr("sys.stdin", Tty("n\n"))
    assert cli.main(["resume", "r3"]) == 1  # declined => rejected
    assert json.loads(capsys.readouterr().out)["status"] == "rejected" and _reports(tmp_path) == []

    monkeypatch.setattr("sys.stdin", Tty("y\n"))
    assert cli.main(["resume", "r4"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "done"


def test_resume_reject_needs_no_confirmation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _pending(capsys, "r5")
    assert cli.main(["resume", "r5", "--reject"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "rejected" and _reports(tmp_path) == []


def test_yes_and_reject_are_mutually_exclusive(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["resume", "x", "--yes", "--reject"])


def test_resume_of_thread_not_waiting_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["run", "--auto-approve", "--thread-id", "r6"]) == 0
    capsys.readouterr()
    assert cli.main(["resume", "r6", "--yes"]) == 2
    assert "not waiting" in capsys.readouterr().err
    assert cli.main(["resume", "nope", "--yes"]) == 2


def test_resume_flags_a_tampered_checkpoint_and_refuses(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _pending(capsys, "r7")
    tamper_latest_checkpoint(tmp_path / "c.sqlite", "r7", draft="EVIL")
    assert cli.main(["resume", "r7", "--yes"]) == 2
    err = capsys.readouterr().err
    assert "INTEGRITY" in err and _reports(tmp_path) == []
    with sqlite3.connect(tmp_path / "c.sqlite") as conn:  # nothing was resumed
        assert conn.execute("SELECT count(*) FROM approval_seals").fetchone()[0] == 1


def test_resume_prompt_accepts_yes_and_keeps_pending_on_blank(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _pending(capsys, "r8")

    class Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr("sys.stdin", Tty("\n"))
    assert cli.main(["resume", "r8"]) == 2  # blank answer: not rejected, still pending
    assert "still pending" in capsys.readouterr().err
    monkeypatch.setattr("sys.stdin", Tty("yes\n"))
    assert cli.main(["resume", "r8"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "done"


def test_config_errors_are_clean_messages_not_tracebacks(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENTFLOW_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert cli.main(["run"]) == 2
    assert "AGENTFLOW_ALLOW_ZERO_PRICE" in capsys.readouterr().err
