"""Tamper-evidence for the human approval.

The checkpoint file is plain SQLite, and the tool arguments that get executed after an approval are
rebuilt from checkpointed state on resume. Anyone who can write that file could therefore change
*what* a human approved. To close that, an HMAC-SHA256 seal is stored (in the same file, but only
verifiable with a key that is NOT in the file) over exactly what the approver is shown:
thread id, tool name and arguments. The publisher recomputes the arguments from state and verifies
the seal immediately before the side effect; any mismatch, or a missing seal, fails closed.

Key: `AGENTFLOW_CHECKPOINT_KEY`, else a generated per-install key file (0600) outside the data dir.
Scope: this detects offline edits to the checkpoint file by someone WITHOUT the key. It does not
protect against an attacker who also holds the key, or who can run the process.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from typing import Any

from agentflow.config import Settings

MIN_KEY_CHARS = 16


class IntegrityError(RuntimeError):
    """The approval seal could not be created/loaded or does not match."""


def _load_key_file(path: Path) -> bytes:
    if os.name != "nt" and path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise IntegrityError(f"{path} must not be readable by group/others (chmod 600)")
    key = path.read_bytes().strip()
    if len(key) < MIN_KEY_CHARS:
        raise IntegrityError(f"{path} holds a key that is too short")
    return key


def load_key(settings: Settings) -> bytes:
    """Env key if set, else the per-install key file (created 0600 on first use)."""
    if settings.checkpoint_key is not None:
        key = settings.checkpoint_key.get_secret_value().encode()
        if len(key) < MIN_KEY_CHARS:
            raise IntegrityError(f"AGENTFLOW_CHECKPOINT_KEY must be at least {MIN_KEY_CHARS} characters")
        return key
    path = settings.checkpoint_key_path
    if path.exists():
        return _load_key_file(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Write a complete 0600 temp file, then hard-link it into place: a concurrent reader sees either no
    # file or a full key, never an empty one; if another process won the race, use its key.
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(secrets.token_hex(32).encode())
    try:
        os.link(tmp, path)
    except FileExistsError:
        pass
    finally:
        tmp.unlink(missing_ok=True)
    return _load_key_file(path)


def _canonical(thread_id: str, action: str, args: dict[str, Any]) -> bytes:
    return json.dumps(
        {"v": 1, "thread": thread_id, "action": action, "args": args},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode()


class Sealer:
    def __init__(self, key: bytes) -> None:
        self._key = key

    @classmethod
    def from_settings(cls, settings: Settings) -> Sealer:
        return cls(load_key(settings))

    def seal(self, thread_id: str, action: str, args: dict[str, Any]) -> str:
        return hmac.new(self._key, _canonical(thread_id, action, args), hashlib.sha256).hexdigest()

    def verify(self, thread_id: str, action: str, args: dict[str, Any], seal: object) -> bool:
        return isinstance(seal, str) and hmac.compare_digest(self.seal(thread_id, action, args), seal)


class SealStore:
    """One seal per thread, kept in the checkpoint database file (separate table)."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, timeout=10)
        conn.execute("CREATE TABLE IF NOT EXISTS approval_seals (thread_id TEXT PRIMARY KEY, seal TEXT NOT NULL)")
        return conn

    def put_if_absent(self, thread_id: str, seal: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("INSERT OR IGNORE INTO approval_seals VALUES (?, ?)", (thread_id, seal))

    def get(self, thread_id: str) -> str | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT seal FROM approval_seals WHERE thread_id = ?", (thread_id,)).fetchone()
        return str(row[0]) if row else None
