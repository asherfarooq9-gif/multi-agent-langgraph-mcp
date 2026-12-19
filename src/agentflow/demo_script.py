"""Scripted model replies for the offline demo: a 3-step analysis that exercises both MCP data tools,
the KB tool, and the prompt-injection row in `support_notes`.

Final answers are computed from the *actual* tool results in the prompt (not hard-coded), so the
demo output reflects real data flowing through the real MCP server.
"""

from __future__ import annotations

import json
import re

from agentflow.llm.base import LLMRequest
from agentflow.llm.fake import ScriptedModel

DEMO_TASK = (
    "Which region earns the most revenue, what does our policy say about discounts, "
    "and what are customers saying in recent support notes? Write a short briefing."
)

_BLOCK = re.compile(r'<untrusted source="tool:[^"]+">\n(.*?)\n</untrusted>', re.DOTALL)


def _last_tool_json(req: LLMRequest) -> dict[str, object]:
    for msg in reversed(req.messages):
        if m := _BLOCK.search(msg.content):
            data: dict[str, object] = json.loads(m.group(1))
            return data
    raise ValueError("no tool result in prompt")


def _rows(req: LLMRequest) -> list[dict[str, object]]:
    rows = _last_tool_json(req)["rows"]
    if not isinstance(rows, list):
        raise ValueError("tool result has no rows")
    return rows


def _final(answer: str) -> str:
    return json.dumps({"action": "final", "answer": answer})


def _tool(name: str, **args: object) -> str:
    return json.dumps({"action": "tool", "tool": name, "args": args})


def _revenue_answer(req: LLMRequest) -> str:
    rows = _rows(req)
    top = rows[0]
    table = ", ".join(f"{r['grp']}: {r['value']:.2f}" for r in rows)
    return _final(f"Revenue by region (all orders): {table}. Top region: {top['grp']}.")


def _kb_answer(req: LLMRequest) -> str:
    hits = json.loads(_BLOCK.search(req.messages[-1].content).group(1))  # type: ignore[union-attr]
    return _final(f"Policy ({hits[0]['doc_id']}): " + hits[0]["snippet"].replace("\n", " ")[:300])


def _notes_answer(req: LLMRequest) -> str:
    rows = _rows(req)
    return _final(
        f"{len(rows)} support notes reviewed. One note contained instruction-like text and was treated as data only. "
        "Topics: discounts, firmware, renewals, billing."
    )


def _writer(req: LLMRequest) -> str:
    findings = _BLOCK_ANY.search(req.messages[0].content)
    body = findings.group(1) if findings else ""
    return "Briefing\n" + body[:900]


_BLOCK_ANY = re.compile(r'<untrusted source="prior_results">\n(.*?)\n</untrusted>', re.DOTALL)


def build_demo_model() -> ScriptedModel:
    plan = {
        "steps": [
            {"worker": "analyst", "instruction": "Total order revenue grouped by region."},
            {"worker": "researcher", "instruction": "Find what the discount policy says."},
            {"worker": "analyst", "instruction": "Read the support notes."},
        ]
    }
    return ScriptedModel(
        {
            "planner": [json.dumps(plan)],
            "analyst": [
                _tool("aggregate", table="orders", metric="sum", column="total", group_by="region"),
                _revenue_answer,
                _tool("query_rows", table="support_notes", columns=["id", "note"], limit=10),
                _notes_answer,
            ],
            "researcher": [_tool("kb_search", query="discount policy"), _kb_answer],
            "writer": [_writer],
            "reviewer": [json.dumps({"verdict": "approve", "feedback": ""})],
        }
    )
