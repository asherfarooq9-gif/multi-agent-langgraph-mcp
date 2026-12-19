"""Regression tests for issues found in the staff security/code review."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from agentflow.mcp_server import db as dbmod
from agentflow.mcp_server.db import Database
from agentflow.tools.base import ToolResult

COUNT = ToolResult(ok=True, text=json.dumps({"rows": [{"value": 80}]}))


async def approve(_: dict[str, Any]) -> dict[str, Any]:
    return {"approved": True, "note": "ok"}


def test_server_main_refuses_missing_db_instead_of_creating_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentflow.mcp_server.server import main

    missing = tmp_path / "typo" / "sample.db"
    monkeypatch.setenv("AGENTFLOW_MCP_DB_PATH", str(missing))
    with pytest.raises(FileNotFoundError):
        main()
    assert not missing.exists()


def test_query_deadline_is_wired_to_progress_handler(sample_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = Database(sample_db)
    monkeypatch.setattr(dbmod, "QUERY_DEADLINE_S", -1.0)
    conn = db._connect()
    with pytest.raises(sqlite3.OperationalError, match="interrupt"):
        conn.execute(
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c LIMIT 5000000) SELECT count(*) FROM c"
        ).fetchall()
    conn.close()
