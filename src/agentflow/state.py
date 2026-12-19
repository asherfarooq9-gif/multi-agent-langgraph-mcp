"""Graph state. Plain JSON-able dicts/lists only, so any checkpointer can persist it and a resumed
run in another process sees exactly what the first one saw."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from agentflow.budget import Usage, add_usage

RUNNING = "running"
TERMINAL_STATUSES = frozenset({"done", "failed", "budget_exceeded", "loop_detected", "rejected"})


class AgentState(TypedDict, total=False):
    task: str
    plan: list[dict[str, str]]  # [{"worker": ..., "instruction": ...}]
    cursor: int  # index of the plan step being worked on
    attempts: int  # failed attempts of the current step
    last_error: str
    results: list[dict[str, Any]]
    draft: str
    verdict: str  # "" | "approve" | "revise"
    feedback: str
    revisions: int
    status: str
    reason: str
    final: str
    report_path: str
    next: str
    route_history: list[str]
    usage: Annotated[Usage, add_usage]
    flags: Annotated[list[str], operator.add]  # injection snippets seen in untrusted text


def initial_state(task: str) -> AgentState:
    from agentflow.budget import zero_usage

    return AgentState(
        task=task,
        plan=[],
        cursor=0,
        attempts=0,
        last_error="",
        results=[],
        draft="",
        verdict="",
        feedback="",
        revisions=0,
        status=RUNNING,
        reason="",
        final="",
        report_path="",
        next="",
        route_history=[],
        usage=zero_usage(),
        flags=[],
    )
