"""Offline end-to-end demo: a 3-step analysis through the real MCP server, with the scripted fake model.

Usage: python scripts/demo.py [--reject]   (default: a human approves the report; --reject declines)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from agentflow.config import Settings
from agentflow.demo_script import DEMO_TASK, build_demo_model
from agentflow.runner import open_deps, run_task
from agentflow.tracing import Tracer


async def main(reject: bool) -> None:
    work = Path(tempfile.mkdtemp(prefix="agentflow-demo-"))
    settings = Settings(
        provider="fake",
        db_path=work / "sample.db",
        checkpoint_path=work / "ckpt.sqlite",
        output_dir=work / "out",
        checkpoint_key_path=work / "checkpoint.key",
    )
    tracer = Tracer()

    async def human(request: dict[str, object]) -> dict[str, object]:
        print(
            f"\n[approval gate] agent wants to run {request['action']!r}; injection flags: {request['injection_flags']}"
        )
        print(f"[approval gate] {'REJECTING' if reject else 'APPROVING'} (scripted human)\n")
        return {"approved": not reject, "note": "demo"}

    async with open_deps(settings, build_demo_model(), tracer) as deps:
        result = await run_task(deps, DEMO_TASK, thread_id="demo", approver=human)

    print("=== TRACE (one JSON event per line) ===")
    for e in tracer.events:
        print(json.dumps({k: v for k, v in e.items() if k not in ("ts", "run_id")}, default=str))
    print("\n=== TOTALS (from trace) ===")
    print(json.dumps(tracer.totals()))
    print("\n=== RESULT ===")
    print(f"status={result.status} reason={result.reason!r} report={result.report_path or '-'}")
    print(result.final)
    print(f"\nusage (state): {result.usage}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reject", action="store_true")
    asyncio.run(main(ap.parse_args().reject))
