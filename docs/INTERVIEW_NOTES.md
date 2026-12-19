# Interview notes

## 10 likely questions

1. **Why LangGraph rather than a plain loop?** I needed checkpointing, conditional edges and a human interrupt that survives a
   process restart. `build_graph` in `graph.py` uses a `StateGraph` with a SQLite checkpointer; `test_no_side_effect_before_approval_and_resume_in_new_session` proves resume from a fresh process.
2. **Why is the supervisor not an LLM?** Routing here is a state machine over plan/draft/verdict (`agents/supervisor.py`). An LLM router costs tokens and can be manipulated into skipping review. LLMs do the work; code decides who works next.
3. **How do you stop runaway cost?** `BudgetTracker` checks steps, tool calls, tokens and cost *before* each call; nodes return usage deltas that a reducer sums in state. Honest caveat: tokens/cost can overshoot by the call already in flight, and cost needs your price config.
4. **How does loop detection work?** Same (tool,args) `loop_threshold` times inside a worker, or same (route, cursor, draft hash) across the supervisor => `loop_detected`. I validate the threshold exceeds retries+1.
5. **What is the human-in-the-loop design?** The publisher builds the report deterministically, then `interrupt()`s with the exact payload. Resume with `{"approved": true}`. Anything other than boolean `True` is a rejection. Gotcha I hit: LangGraph treats `None`/`{}` resume values as no answer and re-interrupts, which hung my first version; `_normalise` in `runner.py` fixes it.
6. **How is the MCP server safe?** No raw SQL. Allow-listed tables/columns, bound parameters, enum operators, row cap, read-only connection, query deadline. Tests throw `' OR 1=1`, `; DROP TABLE`, `UNION SELECT` at values, table, column, ORDER BY and GROUP BY (`tests/test_db.py`).
7. **How do you handle prompt injection?** Tool/KB text is fenced in `<untrusted>` blocks and scanned; flags are traced and shown to the approver; a deterministic reviewer rule rejects drafts that echo flagged text. The strong defence is structural: a compromised analyst cannot call `save_report` (role allow-list, `test_compromised_model_cannot_call_side_effect_tool_from_a_worker`).
8. **How do you test agents without an LLM?** `ScriptedModel` returns scripted replies per agent, can raise errors, and can compute replies from the prompt. That makes timeouts, malformed output, budget and rejection tests deterministic. Limit: it doesn't test real model behaviour.
9. **What happens when a tool times out?** `asyncio.wait_for` per call, `tool_retries` retries, then `ToolUnavailable` fails the step; the supervisor retries the step up to `max_step_retries`, then the run ends `failed` with the reason (`test_tool_timeout_retries_then_step_retry_then_fails`: 4 attempts total).
10. **What would you change for production?** Measure real-model quality/cost with an eval set, Postgres checkpointer, OpenTelemetry export, a classifier for injection flags, auth and per-tenant budgets, and a vector store if the KB grows.

## 5 things to understand before listing this on a CV

1. How `interrupt()` + checkpointer work: the node restarts from the top on resume, so pre-interrupt code must be free/idempotent.
2. The difference between *logical* tool errors (shown to the model) and *infrastructure* errors (retried, then fail the step).
3. Why the fake model proves orchestration only. Never claim the agents "work well" on real LLMs: that was not measured.
4. Which defences against injection are heuristics (fencing, regex) vs structural (allow-lists, approval gate, derived file names).
5. What MCP is here: a stdio subprocess server with three read-only tools, consumed via `ClientSession`; and that the real Anthropic/OpenAI adapters were never run against the real APIs. Run them yourself with your own keys before claiming otherwise.
