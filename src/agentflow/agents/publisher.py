"""Publisher: the only node that causes a side effect, gated by a human-approval interrupt.

`interrupt()` re-runs this node from the top on resume, so everything before it must be cheap and
idempotent: no model calls, no writes. The write happens strictly after approval.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from agentflow.agents.common import NodeContext
from agentflow.state import AgentState


async def publisher_body(ctx: NodeContext, state: AgentState) -> dict[str, Any]:
    args = {"title": f"Analysis: {state['task'][:60]}", "body": state["draft"]}
    request = {"action": "save_report", "args": args, "injection_flags": state.get("flags", [])}
    decision = interrupt(request)
    # Fail closed: only an explicit boolean True approves.
    approved = isinstance(decision, dict) and decision.get("approved") is True
    note = str(decision.get("note", "")) if isinstance(decision, dict) else ""
    ctx.deps.tracer.emit("approval", approved=approved, note=note)
    if not approved:
        return {"status": "rejected", "reason": note or "rejected by human reviewer", "final": state["draft"]}
    try:
        path = ctx.deps.side_effects.run("save_report", args, approved=True)
    except OSError as exc:  # e.g. read-only volume: a terminal state, not a traceback after approval
        ctx.deps.tracer.emit("side_effect_failed", tool="save_report", error=type(exc).__name__)
        return {"status": "failed", "reason": f"report could not be saved: {type(exc).__name__}"}
    ctx.deps.tracer.emit("side_effect", tool="save_report", path=path)
    return {"status": "done", "final": state["draft"], "report_path": path}
