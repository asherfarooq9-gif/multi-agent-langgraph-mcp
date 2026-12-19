"""Run / resume the graph with an SQLite checkpointer and a pluggable approval callback."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from agentflow.agents.publisher import approval_request, sealed_args
from agentflow.config import Settings
from agentflow.deps import Deps
from agentflow.graph import build_graph
from agentflow.integrity import Sealer, SealStore
from agentflow.kb import KnowledgeBase
from agentflow.llm.base import LLMProvider
from agentflow.mcp_server.seed import ensure_sample_db
from agentflow.state import AgentState, initial_state
from agentflow.tools.base import ToolClient
from agentflow.tools.local import CompositeTools, LocalTools
from agentflow.tools.mcp_client import McpToolClient, server_params
from agentflow.tools.side_effects import SideEffectRegistry
from agentflow.tracing import Tracer

KB_DIR = Path(__file__).parent / "resources" / "kb"
MAX_APPROVAL_ROUNDS = 3
Approver = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class ThreadStateError(ValueError):
    """Thread id does not fit the operation: re-running an existing thread, or resuming an unknown one."""


@dataclass
class RunResult:
    thread_id: str
    status: str  # a terminal status, or "awaiting_approval"
    reason: str
    final: str
    report_path: str
    usage: dict[str, Any]
    pending_approval: dict[str, Any] | None = None


@asynccontextmanager
async def open_deps(
    settings: Settings, model: LLMProvider, tracer: Tracer | None = None, tools: ToolClient | None = None
) -> AsyncIterator[Deps]:
    """Build Deps. With `tools=None` this starts the real MCP server subprocess and a KB-backed local tool."""
    async with AsyncExitStack() as stack:
        if tools is None:
            ensure_sample_db(settings.db_path)
            mcp = await stack.enter_async_context(
                McpToolClient(
                    server_params(settings.db_path, settings.mcp_max_rows), call_timeout_s=settings.tool_timeout_s
                )
            )
            tools = CompositeTools([mcp, LocalTools(KnowledgeBase(KB_DIR))])
        specs = {s.name: s for s in await tools.list_tools()}
        yield Deps(
            settings=settings,
            model=model,
            tools=tools,
            tracer=tracer or Tracer(),
            side_effects=SideEffectRegistry(settings.output_dir),
            sealer=Sealer.from_settings(settings),
            tool_specs=specs,
        )


def _config(settings: Settings, thread_id: str) -> RunnableConfig:
    # recursion_limit is the framework-level backstop behind our own step budget.
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": settings.max_steps * 3 + 10}


async def _drive(deps: Deps, thread_id: str, first_input: Any, approver: Approver | None) -> RunResult:
    settings = deps.settings
    settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_path)) as saver:
        graph = build_graph(deps, saver)
        config = _config(settings, thread_id)
        exists = bool((await graph.aget_state(config)).values)
        if isinstance(first_input, Command) and not exists:
            raise ThreadStateError(f"no such thread: {thread_id!r}")
        if not isinstance(first_input, Command) and exists:
            # Reducers (usage, flags) add to the stored state, so a re-run would inherit old spend.
            raise ThreadStateError(f"thread {thread_id!r} already exists; use a new thread id or resume it")
        store = SealStore(settings.checkpoint_path)
        payload: Any = first_input
        if isinstance(payload, Command):  # resume: attach the stored seal for the publisher to verify
            payload = Command(resume=_with_seal(_normalise(payload.resume), store, thread_id))
        for _ in range(MAX_APPROVAL_ROUNDS):
            await graph.ainvoke(payload, config)
            snap = await graph.aget_state(config)
            pending = [i.value for t in snap.tasks for i in t.interrupts]
            if not pending:
                break
            request = pending[0]
            # Seal what the approver is shown, now, in the process that produced it (first one wins).
            store.put_if_absent(thread_id, deps.sealer.seal(thread_id, request["action"], sealed_args(request)))
            deps.tracer.emit("approval_requested", action=request["action"], flags=request["injection_flags"])
            if approver is None:
                return _result(thread_id, snap.values, pending=request)
            payload = Command(resume=_with_seal(_normalise(await approver(request)), store, thread_id))
        else:
            raise RuntimeError("approval requested repeatedly; aborting to avoid an endless loop")
    return _result(thread_id, snap.values)


def _normalise(raw: Any) -> dict[str, Any]:
    """Always resume with a non-empty dict. LangGraph treats falsy resume values (None, {}) as
    'no answer', which would re-interrupt forever; the publisher then fails closed on non-True."""
    if isinstance(raw, dict):
        return {"approved": raw.get("approved"), "note": str(raw.get("note", ""))}
    return {"approved": None, "note": "malformed decision"}


def _with_seal(decision: dict[str, Any], store: SealStore, thread_id: str) -> dict[str, Any]:
    return {**decision, "thread_id": thread_id, "seal": store.get(thread_id)}


def _result(thread_id: str, values: dict[str, Any], pending: dict[str, Any] | None = None) -> RunResult:
    return RunResult(
        thread_id=thread_id,
        status="awaiting_approval" if pending else values.get("status", "unknown"),
        reason=values.get("reason", ""),
        final=values.get("final", ""),
        report_path=values.get("report_path", ""),
        usage=dict(values.get("usage", {})),
        pending_approval=pending,
    )


async def run_task(deps: Deps, task: str, thread_id: str, approver: Approver | None = None) -> RunResult:
    """Start a run. Without an approver, a run that needs approval is checkpointed and returned as pending."""
    return await _drive(deps, thread_id, initial_state(task), approver)


async def resume_task(deps: Deps, thread_id: str, decision: dict[str, Any]) -> RunResult:
    """Resume a checkpointed, interrupted run (possibly from a different process) with a decision."""
    return await _drive(deps, thread_id, Command(resume=_normalise(decision)), None)


async def pending_approval(deps: Deps, thread_id: str) -> dict[str, Any] | None:
    """What a human would be approving right now, rebuilt from the checkpoint, plus whether the seal still matches.

    Returns None when the thread exists but is not waiting at the approval gate."""
    settings = deps.settings
    if not settings.checkpoint_path.exists():
        raise ThreadStateError(f"no such thread: {thread_id!r}")
    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_path)) as saver:
        graph = build_graph(deps, saver)
        snap = await graph.aget_state(_config(settings, thread_id))
    if not snap.values:
        raise ThreadStateError(f"no such thread: {thread_id!r}")
    if not any(i for t in snap.tasks for i in t.interrupts):
        return None
    req = approval_request(cast(AgentState, snap.values))
    seal = SealStore(settings.checkpoint_path).get(thread_id)
    return {
        "thread_id": thread_id,
        "tool": req["action"],
        "arguments": req["args"],
        "injection_flags": req["injection_flags"],
        "reviewer_verdict": req["reviewer_verdict"],
        "reviewer_feedback": snap.values.get("feedback", ""),
        "integrity_ok": deps.sealer.verify(thread_id, req["action"], sealed_args(req), seal),
    }
