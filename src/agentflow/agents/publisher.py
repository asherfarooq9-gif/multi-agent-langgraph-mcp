"""Publisher: the only node that causes a side effect, gated by a human-approval interrupt.

`interrupt()` re-runs this node from the top on resume, so everything before it must be cheap and
idempotent: no model calls, no writes. The write happens strictly after approval.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from agentflow.agents.common import NodeContext
from agentflow.state import AgentState


def approval_request(state: AgentState) -> dict[str, Any]:
    """What the human is shown, and what gets sealed: the tool name and its exact arguments."""
    args = {"title": f"Analysis: {state['task'][:60]}", "body": state["draft"]}
    return {
        "action": "save_report",
        "args": args,
        "injection_flags": state.get("flags", []),
        "reviewer_verdict": state.get("verdict", ""),
    }


def sealed_args(request: dict[str, Any]) -> dict[str, Any]:
    """Everything the approver is shown (not just the tool arguments) is covered by the seal."""
    return {
        "args": request["args"],
        "injection_flags": request["injection_flags"],
        "reviewer_verdict": request["reviewer_verdict"],
    }


async def publisher_body(ctx: NodeContext, state: AgentState) -> dict[str, Any]:
    request = approval_request(state)
    args = request["args"]
    decision = interrupt(request)
    # Fail closed: only an explicit boolean True approves.
    approved = isinstance(decision, dict) and decision.get("approved") is True
    note = str(decision.get("note", "")) if isinstance(decision, dict) else ""
    ctx.deps.tracer.emit("approval", approved=approved, note=note)
    if not approved:
        return {"status": "rejected", "reason": note or "rejected by human reviewer", "final": state["draft"]}
    # Fail closed unless the arguments rebuilt from checkpointed state are exactly what was sealed.
    sealed_ok = isinstance(decision, dict) and ctx.deps.sealer.verify(
        str(decision.get("thread_id", "")), request["action"], sealed_args(request), decision.get("seal")
    )
    if not sealed_ok:
        ctx.deps.tracer.emit("approval_integrity_failed", action=request["action"])
        return {
            "status": "failed",
            "reason": "approval integrity check failed (checkpoint modified or seal missing); nothing executed",
        }
    try:
        path = ctx.deps.side_effects.run("save_report", args, approved=True)
    except OSError as exc:  # e.g. read-only volume: a terminal state, not a traceback after approval
        ctx.deps.tracer.emit("side_effect_failed", tool="save_report", error=type(exc).__name__)
        return {"status": "failed", "reason": f"report could not be saved: {type(exc).__name__}"}
    ctx.deps.tracer.emit("side_effect", tool="save_report", path=path)
    return {"status": "done", "final": state["draft"], "report_path": path}
