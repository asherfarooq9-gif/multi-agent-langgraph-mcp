"""Command line: run the offline demo workflow or resume an interrupted one."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict

from agentflow.config import Settings
from agentflow.demo_script import DEMO_TASK, build_demo_model
from agentflow.llm.factory import build_provider
from agentflow.runner import RunResult, ThreadStateError, open_deps, resume_task, run_task
from agentflow.tracing import Tracer


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agentflow")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--trace", action="store_true", help="print JSON trace events to stderr (or AGENTFLOW_TRACE=1)")
    sub = p.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run a task", parents=[common])
    run.add_argument("task", nargs="?", default=DEMO_TASK)
    run.add_argument("--thread-id", default=None)
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--auto-approve", action="store_true")
    mode.add_argument("--auto-reject", action="store_true")
    res = sub.add_parser("resume", help="resume a run that is waiting for approval", parents=[common])
    res.add_argument("thread_id")
    res.add_argument("--reject", action="store_true")
    return p


async def _ask_human(request: dict[str, object]) -> dict[str, object]:
    print("\nAPPROVAL REQUIRED:\n" + json.dumps(request, indent=2))
    answer = await asyncio.to_thread(input, "Approve this side effect? [y/N] ")
    return {"approved": answer.strip().lower() == "y", "note": "interactive"}


async def _main(argv: list[str]) -> RunResult:
    args = _parser().parse_args(argv)
    settings = Settings()
    tracer = Tracer()
    model = build_provider(settings, build_demo_model() if settings.provider == "fake" else None)
    async with open_deps(settings, model, tracer) as deps:
        if args.cmd == "resume":
            return await resume_task(deps, args.thread_id, {"approved": not args.reject, "note": "cli"})
        approver = None
        if args.auto_approve:
            approver = _const({"approved": True, "note": "auto"})
        elif args.auto_reject:
            approver = _const({"approved": False, "note": "auto-reject"})
        elif sys.stdin.isatty():
            approver = _ask_human
        return await run_task(deps, args.task, args.thread_id or uuid.uuid4().hex[:8], approver)


def _const(decision: dict[str, object]) -> Callable[[dict[str, object]], Awaitable[dict[str, object]]]:
    async def approver(_: dict[str, object]) -> dict[str, object]:
        return decision

    return approver


@contextmanager
def _trace_to_stderr(enabled: bool) -> Iterator[None]:
    """Route `agentflow.trace` JSON lines (one event each) to stderr, only while enabled."""
    if not enabled:
        yield
        return
    logger = logging.getLogger("agentflow.trace")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    old_level, old_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False  # the root handler would print every line a second time
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING)
    args_list = argv if argv is not None else sys.argv[1:]
    try:
        trace = _parser().parse_known_args(args_list)[0].trace or Settings().trace
        with _trace_to_stderr(trace):
            result = asyncio.run(_main(args_list))
    except ThreadStateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(asdict(result), indent=2, default=str))
    return 0 if result.status in {"done", "awaiting_approval"} else 1


if __name__ == "__main__":
    sys.exit(main())
