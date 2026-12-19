from __future__ import annotations

from langgraph.graph import END

from agentflow.agents.supervisor import supervise
from agentflow.config import Settings
from agentflow.state import AgentState

S = Settings(max_step_retries=1, loop_threshold=3, max_revisions=2)
PLAN = [{"worker": "analyst", "instruction": "x"}, {"worker": "researcher", "instruction": "y"}]


def st(**kw: object) -> AgentState:
    base: AgentState = {"plan": PLAN, "cursor": 0, "attempts": 0, "draft": "", "verdict": "", "revisions": 0}
    base.update(kw)  # type: ignore[typeddict-item]
    return base


def test_routes_through_plan_then_writer_reviewer_publisher() -> None:
    assert supervise(st(), S)["next"] == "analyst"
    assert supervise(st(cursor=1), S)["next"] == "researcher"
    assert supervise(st(cursor=2), S)["next"] == "writer"
    assert supervise(st(cursor=2, draft="d"), S)["next"] == "reviewer"
    assert supervise(st(cursor=2, draft="d", verdict="approve"), S)["next"] == "publisher"
    assert supervise(st(cursor=2, draft="d", verdict="revise"), S)["next"] == "writer"


def test_stops_when_terminal_or_exhausted() -> None:
    assert supervise(st(status="done"), S) == {"next": END}
    out = supervise(st(attempts=2, last_error="boom"), S)
    assert out["status"] == "failed" and "boom" in out["reason"]
    out = supervise(st(cursor=2, draft="d", verdict="revise", revisions=2), S)
    assert out["status"] == "failed" and "review_failed" in out["reason"]
    assert supervise(st(plan=[]), S)["status"] == "failed"


def test_loop_detection_on_repeated_route() -> None:
    state = st(cursor=2, draft="same", verdict="revise", route_history=["writer|2|" + _h("same")] * 2)
    out = supervise(state, Settings(max_revisions=99, loop_threshold=3))
    assert out["status"] == "loop_detected"


def test_progress_does_not_trigger_loop() -> None:
    state = st(route_history=["analyst|0|x", "researcher|1|x"])
    assert supervise(state, S)["next"] == "analyst"


def _h(draft: str) -> str:
    import hashlib

    return hashlib.sha256(draft.encode()).hexdigest()[:8]
