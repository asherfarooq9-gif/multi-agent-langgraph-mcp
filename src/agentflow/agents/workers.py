"""Worker agents (researcher, analyst): a bounded model <-> tool loop over the role's allowed tools."""

from __future__ import annotations

import json
from typing import Any

from agentflow.agents.common import NodeContext, StepFailed
from agentflow.deps import ROLE_TOOLS
from agentflow.llm.base import Message
from agentflow.protocol import parse_action
from agentflow.security import UNTRUSTED_RULE, scan_injection, wrap_untrusted
from agentflow.state import AgentState

# Up to 5 plan steps x 4000-char answers; the default 6000 cap silently dropped later findings.
PRIOR_RESULTS_MAX_CHARS = 25_000

ROLE_BRIEF = {
    "researcher": "You research questions using the local knowledge base.",
    "analyst": "You answer data questions by querying the sales database through tools. Prefer aggregate for totals.",
}


def system_prompt(ctx: NodeContext, role: str) -> str:
    specs = [
        {"name": s.name, "description": s.description, "input_schema": s.input_schema}
        for n, s in sorted(ctx.deps.tool_specs.items())
        if n in ROLE_TOOLS[role]
    ]
    return (
        f"You are the {role} agent. {ROLE_BRIEF[role]}\nTools: {json.dumps(specs)}\n"
        'Reply with ONLY one JSON object: {"action":"tool","tool":"<name>","args":{...}} to call a tool, '
        'or {"action":"final","answer":"<concise findings with the key numbers>"} when done.\n' + UNTRUSTED_RULE
    )


def prior_results_block(results: list[dict[str, Any]]) -> str:
    if not results:
        return "(none)"
    text = "\n".join(f"[step {r['step']}] {r['output']}" for r in results)
    return wrap_untrusted("prior_results", text, limit=PRIOR_RESULTS_MAX_CHARS)


async def worker_body(role: str, ctx: NodeContext, state: AgentState) -> dict[str, Any]:
    step = state["plan"][state["cursor"]]
    messages = [
        Message(
            role="user",
            content=(
                f"Overall task: {state['task']}\nYour step: {step['instruction']}\n"
                f"Prior results:\n{prior_results_block(state.get('results', []))}"
            ),
        )
    ]
    system = system_prompt(ctx, role)
    for _ in range(ctx.deps.settings.max_tool_turns):
        action = await ctx.ask_parsed(role, system, messages, parse_action)
        if action.action == "final":
            flags = scan_injection(action.answer)
            if flags:
                ctx.flags.extend(flags)
                ctx.deps.tracer.emit("injection_flagged", node=ctx.node, source="model_output", snippets=flags)
            result = {"step": state["cursor"], "worker": role, "output": action.answer}
            return {
                "results": [*state.get("results", []), result],
                "cursor": state["cursor"] + 1,
                "attempts": 0,
                "last_error": "",
            }
        obs = await ctx.call_tool(role, action.tool, action.args)
        messages.append(Message(role="assistant", content=json.dumps(action.model_dump())))
        messages.append(Message(role="user", content=f"Tool result (ok={obs.ok}):\n{obs.text}"))
    raise StepFailed(f"no final answer within {ctx.deps.settings.max_tool_turns} tool turns")
