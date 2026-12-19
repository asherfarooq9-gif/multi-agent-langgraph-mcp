"""Planner: turns the task into 1..N ordered steps, each assigned to a worker role."""

from __future__ import annotations

import json
from functools import partial
from typing import Any

from agentflow.agents.common import NodeContext, StepFailed
from agentflow.llm.base import Message
from agentflow.protocol import PlanModel, parse_model
from agentflow.state import AgentState

SYSTEM = (
    "You are the planner. Break the user's task into at most {n} ordered steps. Workers: "
    "'researcher' (searches the local knowledge base of policy/strategy documents) and 'analyst' "
    "(queries the sales database: customers, products, orders, support_notes). "
    'Reply with ONLY JSON: {{"steps": [{{"worker": "researcher|analyst", "instruction": "..."}}]}}.'
)


async def plan_body(ctx: NodeContext, state: AgentState) -> dict[str, Any]:
    n = ctx.deps.settings.max_plan_steps
    plan = await ctx.ask_parsed(
        "planner",
        SYSTEM.format(n=n),
        [Message(role="user", content=f"Task: {state['task']}")],
        partial(parse_model, model=PlanModel),
    )
    if len(plan.steps) > n:
        raise StepFailed(f"plan has {len(plan.steps)} steps; maximum is {n}")
    steps = [s.model_dump() for s in plan.steps]
    ctx.deps.tracer.emit("plan", steps=json.dumps(steps))
    return {"plan": steps}
