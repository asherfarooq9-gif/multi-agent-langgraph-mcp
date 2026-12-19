"""Side-effecting tools. The ONLY way to run one is through `SideEffectRegistry.run(..., approved=True)`.

Keeping them out of the MCP/read-only path means no worker agent can reach them at all; only the
publisher node can, and only after a human approval interrupt.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

MAX_REPORT_CHARS = 20_000


class ApprovalRequired(RuntimeError):
    """A side-effecting tool was invoked without human approval."""


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "report"


class SideEffectRegistry:
    SIDE_EFFECTING = frozenset({"save_report"})

    def __init__(self, output_dir: Path) -> None:
        self._dir = output_dir

    def run(self, name: str, args: dict[str, Any], *, approved: bool) -> str:
        if name not in self.SIDE_EFFECTING:
            raise KeyError(f"unknown side-effecting tool {name!r}")
        if not approved:
            raise ApprovalRequired(f"{name} requires human approval")
        return self._save_report(str(args["title"]), str(args["body"]))

    def _save_report(self, title: str, body: str) -> str:
        """Write markdown under output_dir. The file name is derived (slug + content hash), never
        taken from model output, so path traversal via model text is impossible."""
        if len(body) > MAX_REPORT_CHARS:
            raise ValueError("report too large")
        digest = hashlib.sha256(body.encode()).hexdigest()[:8]
        self._dir.mkdir(parents=True, exist_ok=True)
        path = (self._dir / f"{_slug(title)}-{digest}.md").resolve()
        if self._dir.resolve() not in path.parents:
            raise ValueError("path escapes output dir")
        path.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
        return str(path)
