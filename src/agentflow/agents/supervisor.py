"""Supervisor: pure routing logic (no LLM) over typed state.

Why rule-based: routing is a state machine over data we already have (plan cursor, draft,
verdict). Letting a model choose the route adds cost and a way to be talked into skipping the
reviewer or publisher. The LLMs do the *work*; this decides *who works next*.
"""

from __future__ import annotations

import hashlib
from typing import Any

from langgraph.graph import END

from agentflow.config import Settings
from agentflow.state import RUNNING, AgentState


def _fail(status: str, reason: str) -> dict[str, Any]:
    return {"next": END, "status": status, "reason": reason}


def pick_target(state: AgentState, settings: Settings) -> str | tuple[str, str]:
    """Return the next node name, or (status, reason) when the run must stop."""
    plan, cursor = state.get("plan", []), state.get("cursor", 0)
    if not plan:
        return ("failed", "planner produced no plan")
    if state.get("attempts", 0) > settings.max_step_retries:
        return ("failed", f"step {cursor} failed after retries: {state.get('last_error', '')}")
    if cursor < len(plan):
        return plan[cursor]["worker"]
    if not state.get("draft"):
        return "writer"
    verdict = state.get("verdict", "")
    if verdict == "":
        return "reviewer"
    if verdict == "approve":
        return "publisher"
    if state.get("revisions", 0) >= settings.max_revisions:
        return ("failed", "review_failed: draft still rejected after max revisions")
    return "writer"


def supervise(state: AgentState, settings: Settings) -> dict[str, Any]:
    if state.get("status", RUNNING) != RUNNING:
        return {"next": END}
    target = pick_target(state, settings)
    if isinstance(target, tuple):
        return _fail(*target)
    draft_hash = hashlib.sha256(state.get("draft", "").encode()).hexdigest()[:8]
    signature = f"{target}|{state.get('cursor', 0)}|{draft_hash}"
    history = [*state.get("route_history", []), signature]
    if history.count(signature) >= settings.loop_threshold:
        return {
            "next": END,
            "status": "loop_detected",
            "reason": f"route {signature} repeated {history.count(signature)}x without progress",
            "route_history": history,
        }
    return {"next": target, "route_history": history}
