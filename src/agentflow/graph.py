"""Assemble the LangGraph: planner -> supervisor <-> {researcher, analyst, writer, reviewer} -> publisher."""

from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentflow.agents.common import make_node
from agentflow.agents.planner import plan_body
from agentflow.agents.publisher import publisher_body
from agentflow.agents.reviewer import reviewer_body
from agentflow.agents.supervisor import supervise
from agentflow.agents.workers import worker_body
from agentflow.agents.writer import writer_body
from agentflow.deps import Deps
from agentflow.state import AgentState

WORKERS = ("researcher", "analyst")


def build_graph(deps: Deps, checkpointer: BaseCheckpointSaver[Any]) -> CompiledStateGraph[Any, Any, Any, Any]:
    # `Any`: langgraph's add_node overloads reject a TypedDict with Annotated reducers under strict mypy.
    g: Any = StateGraph(AgentState)

    g.add_node("planner", make_node(deps, "planner", plan_body))
    for role in WORKERS:
        g.add_node(role, make_node(deps, role, partial(worker_body, role), retry_step=True))
    g.add_node("writer", make_node(deps, "writer", writer_body))
    g.add_node("reviewer", make_node(deps, "reviewer", reviewer_body))
    g.add_node("publisher", make_node(deps, "publisher", publisher_body))

    async def supervisor(state: AgentState) -> dict[str, Any]:
        update = supervise(state, deps.settings)
        deps.tracer.emit("route", next=update["next"], status=update.get("status"), reason=update.get("reason"))
        return update

    g.add_node("supervisor", supervisor)

    g.add_edge(START, "planner")
    g.add_edge("planner", "supervisor")
    targets = {n: n for n in (*WORKERS, "writer", "reviewer", "publisher")} | {END: END}
    g.add_conditional_edges("supervisor", lambda s: s["next"], targets)
    for node in (*WORKERS, "writer", "reviewer"):
        g.add_edge(node, "supervisor")
    g.add_edge("publisher", END)
    compiled: CompiledStateGraph[Any, Any, Any, Any] = g.compile(checkpointer=checkpointer)
    return compiled
