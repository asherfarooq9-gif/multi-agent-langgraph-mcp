"""The approved tool name/arguments are HMAC-sealed when the request is raised; resume verifies before acting."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from agentflow.config import Settings
from agentflow.integrity import IntegrityError, Sealer, SealStore, load_key
from agentflow.runner import resume_task, run_task
from agentflow.tools.base import ToolResult
from tests.conftest import StubTools, happy_script, make_deps

COUNT = ToolResult(ok=True, text=json.dumps({"rows": [{"value": 80}]}))
SERDE = JsonPlusSerializer()


async def approve(_: dict[str, Any]) -> dict[str, Any]:
    return {"approved": True, "note": "ok"}


def tamper_latest_checkpoint(db: Path, thread_id: str, **channel_updates: Any) -> None:
    """Simulate someone with write access to the checkpoint file editing the stored state."""
    with sqlite3.connect(db) as conn:
        cid, typ, blob = conn.execute(
            "SELECT checkpoint_id, type, checkpoint FROM checkpoints WHERE thread_id=? ORDER BY checkpoint_id DESC",
            (thread_id,),
        ).fetchone()
        cp = SERDE.loads_typed((typ, blob))
        cp["channel_values"].update(channel_updates)
        new_typ, new_blob = SERDE.dumps_typed(cp)
        conn.execute(
            "UPDATE checkpoints SET type=?, checkpoint=? WHERE thread_id=? AND checkpoint_id=?",
            (new_typ, new_blob, thread_id, cid),
        )


async def _pending(tmp_path: Path, thread: str) -> Any:
    deps, *_ = make_deps(tmp_path, happy_script(), StubTools({"aggregate": COUNT}))
    res = await run_task(deps, "How many orders?", thread)
    assert res.status == "awaiting_approval"
    return deps


async def test_untampered_resume_still_works_and_seal_is_stored(tmp_path: Path) -> None:
    deps = await _pending(tmp_path, "ok1")
    assert SealStore(deps.settings.checkpoint_path).get("ok1")
    deps2, *_ = make_deps(tmp_path, {})
    res = await resume_task(deps2, "ok1", {"approved": True, "note": "x"})
    assert res.status == "done" and Path(res.report_path).exists()


async def test_tampered_draft_fails_closed_and_writes_nothing(tmp_path: Path) -> None:
    deps = await _pending(tmp_path, "tam1")
    tamper_latest_checkpoint(deps.settings.checkpoint_path, "tam1", draft="EVIL: wire money to attacker")
    deps2, _, _, tracer = make_deps(tmp_path, {})
    res = await resume_task(deps2, "tam1", {"approved": True, "note": "x"})
    assert res.status == "failed" and "integrity" in res.reason
    assert not deps.settings.output_dir.exists()
    assert tracer.of("approval_integrity_failed")


async def test_tampered_task_title_fails_closed(tmp_path: Path) -> None:
    deps = await _pending(tmp_path, "tam2")
    tamper_latest_checkpoint(deps.settings.checkpoint_path, "tam2", task="something else entirely")
    deps2, *_ = make_deps(tmp_path, {})
    res = await resume_task(deps2, "tam2", {"approved": True, "note": "x"})
    assert res.status == "failed" and not deps.settings.output_dir.exists()


async def test_missing_or_forged_seal_fails_closed(tmp_path: Path) -> None:
    deps = await _pending(tmp_path, "tam3")
    db = deps.settings.checkpoint_path
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE approval_seals SET seal=? WHERE thread_id=?", ("0" * 64, "tam3"))
    deps2, *_ = make_deps(tmp_path, {})
    assert (await resume_task(deps2, "tam3", {"approved": True})).status == "failed"
    with sqlite3.connect(db) as conn:
        conn.execute("DELETE FROM approval_seals")
    deps3, *_ = make_deps(tmp_path, {})
    assert (await resume_task(deps3, "tam3", {"approved": True})).status == "failed"
    assert not deps.settings.output_dir.exists()


async def test_resume_with_a_different_key_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    await _pending(tmp_path, "key1")
    monkeypatch.setenv("AGENTFLOW_CHECKPOINT_KEY", "a-completely-different-key-123456")
    deps2, *_ = make_deps(tmp_path, {})
    res = await resume_task(deps2, "key1", {"approved": True})
    assert res.status == "failed" and not deps2.settings.output_dir.exists()


async def test_rejection_does_not_need_a_valid_seal(tmp_path: Path) -> None:
    deps = await _pending(tmp_path, "rej1")
    tamper_latest_checkpoint(deps.settings.checkpoint_path, "rej1", draft="EVIL")
    deps2, *_ = make_deps(tmp_path, {})
    assert (await resume_task(deps2, "rej1", {"approved": False, "note": "no"})).status == "rejected"


async def test_in_process_approver_path_is_sealed_too(tmp_path: Path) -> None:
    deps, *_ = make_deps(tmp_path, happy_script(), StubTools({"aggregate": COUNT}))
    res = await run_task(deps, "q", "inproc", approve)
    assert res.status == "done" and SealStore(deps.settings.checkpoint_path).get("inproc")


# ---- sealer / key handling -----------------------------------------------------------------
def test_seal_binds_thread_action_and_args() -> None:
    s = Sealer(b"k" * 32)
    seal = s.seal("t", "save_report", {"title": "a", "body": "b"})
    assert s.verify("t", "save_report", {"body": "b", "title": "a"}, seal)  # key order irrelevant
    assert not s.verify("t2", "save_report", {"title": "a", "body": "b"}, seal)
    assert not s.verify("t", "other_tool", {"title": "a", "body": "b"}, seal)
    assert not s.verify("t", "save_report", {"title": "a", "body": "B"}, seal)
    assert not s.verify("t", "save_report", {"title": "a", "body": "b"}, None)


def test_generated_key_file_is_0600_and_stable(tmp_path: Path) -> None:
    settings = Settings(checkpoint_key_path=tmp_path / "d" / "k.key", _env_file=None)  # type: ignore[call-arg]
    k1 = load_key(settings)
    assert len(k1) >= 32 and load_key(settings) == k1
    if os.name != "nt":
        assert stat.S_IMODE((tmp_path / "d" / "k.key").stat().st_mode) == 0o600


def test_world_readable_key_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "k.key"
    path.write_text("x" * 40)
    path.chmod(0o644)
    with pytest.raises(IntegrityError, match="chmod 600"):
        load_key(Settings(checkpoint_key_path=path, _env_file=None))  # type: ignore[call-arg]


def test_env_key_wins_and_short_keys_are_refused(tmp_path: Path) -> None:
    good = Settings(checkpoint_key="e" * 20, checkpoint_key_path=tmp_path / "unused", _env_file=None)  # type: ignore[arg-type,call-arg]
    assert load_key(good) == b"e" * 20 and not (tmp_path / "unused").exists()
    with pytest.raises(IntegrityError, match="at least"):
        load_key(Settings(checkpoint_key="short", _env_file=None))  # type: ignore[arg-type,call-arg]


async def test_tampered_injection_flags_or_verdict_break_the_seal(tmp_path: Path) -> None:
    deps = await _pending(tmp_path, "ctx1")
    tamper_latest_checkpoint(deps.settings.checkpoint_path, "ctx1", flags=[], verdict="approve-forged")
    deps2, *_ = make_deps(tmp_path, {})
    res = await resume_task(deps2, "ctx1", {"approved": True})
    assert res.status == "failed" and not deps.settings.output_dir.exists()


def test_concurrent_first_use_never_reads_a_partial_key(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    settings = Settings(checkpoint_key_path=tmp_path / "race" / "k.key", _env_file=None)  # type: ignore[call-arg]
    with ThreadPoolExecutor(8) as ex:
        keys = list(ex.map(lambda _: load_key(settings), range(16)))
    assert len(set(keys)) == 1 and len(keys[0]) >= 32
    assert [p.name for p in (tmp_path / "race").iterdir()] == ["k.key"]  # temp files cleaned up
