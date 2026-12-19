# Design decisions (plain-language trade-offs)

1. **Deterministic supervisor, LLM workers.** The router is a function over state (plan cursor, draft, verdict). Cost: less
   "autonomous". Benefit: no tokens spent on routing, fully unit-testable, and a manipulated model cannot skip the reviewer or
   the approval gate. If I needed dynamic re-planning I would add an LLM *proposal* that the code validates.
2. **JSON text protocol instead of vendor tool-calling.** Workers return `{"action":"tool"...}` or `{"action":"final"...}`,
   validated by strict pydantic models. Cost: less polished than native function-calling and more prompt tokens. Benefit: the
   same graph works on the fake, Anthropic and OpenAI, and malformed output is a first-class, testable failure.
3. **Scripted fake model keyed by agent.** Per-purpose queues (and callables that read the prompt) make routing/retry/failure
   tests deterministic and let the demo compute answers from real tool output. Cost: it proves orchestration, not model quality.
4. **No raw SQL tool.** The MCP tools take structured arguments; identifiers are *selected from* an allow-list and values are
   bound. A "run any SELECT" tool is more flexible, but one parser/regex mistake equals data exfiltration. Read-only
   connection + allow-list + parameters are independent layers, so one failing does not break the others.
5. **Budget = state + per-node tracker.** Usage lives in graph state (survives checkpoint/resume) as deltas summed by a
   reducer. Limits are checked *before* each call, so call counts are hard caps; tokens/cost can overshoot by one in-flight
   call (unknowable in advance). `recursion_limit` is a framework-level backstop.
6. **Two kinds of tool failure.** Logical errors (bad table, bad args) are shown to the model so it can fix them. Infrastructure
   errors (timeout, dead server) are retried, then fail the *step*; the model is not asked to "reason about" a dead server.
7. **Loop detection at two levels.** Identical (tool,args) inside a node, and identical (route, cursor, draft-hash) across the
   supervisor. `loop_threshold` must exceed `max_step_retries + 1` (validated), otherwise legitimate retries would look like loops.
8. **Approval via `interrupt()`, publisher has no LLM calls.** `interrupt()` re-executes the node on resume, so everything
   before it must be free and idempotent. The only side-effecting tool sits behind an `approved=True` argument that only the
   publisher passes; approval fails closed (anything but boolean `True` = reject; falsy resume values are normalised because
   LangGraph treats `None`/`{}` as "no answer" and would loop).
9. **Structural defence beats detection for prompt injection.** Fencing + regex flags help the reviewer and the trace, but they
   can be bypassed. What actually bounds damage: per-role tool allow-lists, the human gate, and report file names derived from
   a slug + content hash (never from model text).
10. **Plain-dict state.** State holds JSON-able dicts/lists, not pydantic objects, so any checkpointer can store it and a
    resumed run in another process deserialises it without custom types. Pydantic is used at the boundaries (model output, settings, tool args).
11. **KB as TF-IDF, not embeddings.** No embedding provider is reachable offline and the project's point is orchestration.
    Swap `KnowledgeBase.search` for a vector store without touching the graph.
12. **mcp 2.x.** Pinned `mcp==2.4.0`, where `FastMCP` became `MCPServer` and client timeouts are float seconds. Tutorials for 1.x will not match.
