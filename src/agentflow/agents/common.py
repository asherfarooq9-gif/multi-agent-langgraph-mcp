"""Shared node machinery: budgeted model calls, guarded tool calls, and the node wrapper that
turns failures into state updates (so a bad tool/model never crashes the graph)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from langgraph.errors import GraphBubbleUp

from agentflow.budget import BudgetExceeded, BudgetTracker
from agentflow.deps import ROLE_TOOLS, Deps
from agentflow.llm.base import (
    LLMRequest,
    LLMResponse,
    Message,
    TransientLLMError,
    compute_cost,
    estimate_tokens,
    request_text,
)
from agentflow.protocol import MalformedOutput
from agentflow.security import scan_injection, wrap_untrusted
from agentflow.state import AgentState
from agentflow.tools.base import ToolUnavailable

T = TypeVar("T")


class StepFailed(Exception):
    """A node could not do its job. Workers' failures are retried; others are terminal."""


class LoopDetected(Exception):
    """The same action was attempted `loop_threshold` times with no progress."""


@dataclass
class Observation:
    ok: bool
    text: str  # already fenced as untrusted
    flags: list[str]


class NodeContext:
    def __init__(self, deps: Deps, budget: BudgetTracker, node: str) -> None:
        self.deps = deps
        self.budget = budget
        self.node = node
        self.flags: list[str] = []
        self._call_counts: dict[str, int] = {}

    async def ask(self, purpose: str, system: str, messages: list[Message]) -> str:
        """One budgeted, traced model call. Provider errors become StepFailed."""
        self.budget.check()
        req = LLMRequest(
            purpose=purpose, system=system, messages=messages, max_tokens=self.deps.settings.max_output_tokens
        )
        settings = self.deps.settings
        resp: LLMResponse | None = None
        for attempt in range(settings.llm_retries + 1):
            self.budget.check()  # before EVERY attempt, so retries cannot run past the budget
            try:
                resp = await self.deps.model.complete(req)
                break
            except TransientLLMError as exc:
                # The failed attempt may still have been billed: charge a pessimistic input estimate.
                est = estimate_tokens(request_text(req))
                cost = compute_cost(est, 0, settings.price_in_per_mtok, settings.price_out_per_mtok)
                self.budget.charge_failed_attempt(est, cost)
                self.deps.tracer.emit(
                    "llm_retry", node=self.node, attempt=attempt, error=str(exc), input_tokens=est, cost_usd=cost
                )
                if attempt == settings.llm_retries:
                    raise StepFailed(f"model call failed after {attempt + 1} attempts: {exc}") from exc
                await asyncio.sleep(settings.llm_retry_backoff_s * 2**attempt)
            except Exception as exc:  # any other provider failure is a step failure, not a crash
                self.deps.tracer.emit("llm_error", node=self.node, error=type(exc).__name__)
                raise StepFailed(f"model call failed: {type(exc).__name__}") from exc
        if resp is None:  # pragma: no cover - the loop either breaks with a response or raises
            raise StepFailed("model call produced no response")
        self.budget.charge_llm(resp)
        self.deps.tracer.emit(
            "llm_call",
            node=self.node,
            model=resp.model,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            cost_usd=resp.cost_usd,
            estimated=resp.estimated,
        )
        self.budget.check()
        return resp.text

    async def ask_parsed(self, purpose: str, system: str, messages: list[Message], parser: Callable[[str], T]) -> T:
        """Call the model and validate the reply; on malformed output, show the model its error and retry."""
        msgs = list(messages)
        last_error = ""
        for attempt in range(self.deps.settings.max_format_retries + 1):
            text = await self.ask(purpose, system, msgs)
            try:
                return parser(text)
            except MalformedOutput as exc:
                last_error = str(exc)
                self.deps.tracer.emit("malformed_output", node=self.node, attempt=attempt, error=last_error)
                msgs = [
                    *msgs,
                    Message(role="assistant", content=text[:500]),
                    Message(role="user", content=f"Invalid reply ({last_error}). Reply again in the required format."),
                ]
        raise StepFailed(f"malformed model output after retries: {last_error}")

    def track_loop(self, signature: str) -> None:
        """Raise when the same signature repeats `loop_threshold` times inside one node."""
        n = self._call_counts.get(signature, 0) + 1
        self._call_counts[signature] = n
        if n >= self.deps.settings.loop_threshold:
            self.deps.tracer.emit("loop_detected", node=self.node, signature=signature[:120])
            raise LoopDetected(f"repeated identical action {n}x: {signature[:80]}")

    async def call_tool(self, role: str, name: str, args: dict[str, Any]) -> Observation:
        """Role allow-list -> loop check -> budget -> timeout/retry -> fence output as untrusted."""
        tracer, settings = self.deps.tracer, self.deps.settings
        if name not in ROLE_TOOLS.get(role, frozenset()):
            tracer.emit("tool_denied", node=self.node, role=role, tool=name)
            return Observation(False, f"error: tool {name!r} is not permitted for role {role!r}", [])
        self.track_loop(f"{name}:{json.dumps(args, sort_keys=True, default=str)}")
        last_failure = "unknown"
        for attempt in range(settings.tool_retries + 1):
            self.budget.charge_tool()
            started = asyncio.get_running_loop().time()
            try:
                result = await asyncio.wait_for(self.deps.tools.call_tool(name, args), settings.tool_timeout_s)
            except TimeoutError:
                last_failure = f"timeout after {settings.tool_timeout_s}s"
            except Exception as exc:  # transport/server crash: same handling as timeout
                last_failure = type(exc).__name__
            else:
                tracer.emit(
                    "tool_call",
                    node=self.node,
                    tool=name,
                    args=args,
                    ok=result.ok,
                    attempt=attempt,
                    ms=round((asyncio.get_running_loop().time() - started) * 1000, 2),
                    chars=len(result.text),
                )
                flags = scan_injection(result.text)
                if flags:
                    tracer.emit("injection_flagged", node=self.node, source=f"tool:{name}", snippets=flags)
                    self.flags.extend(flags)
                return Observation(result.ok, wrap_untrusted(f"tool:{name}", result.text), flags)
            tracer.emit("tool_call", node=self.node, tool=name, ok=False, attempt=attempt, error=last_failure)
        raise ToolUnavailable(f"{name} unavailable after {settings.tool_retries + 1} attempts: {last_failure}")


Body = Callable[[NodeContext, AgentState], Awaitable[dict[str, Any]]]


def make_node(
    deps: Deps, name: str, body: Body, *, retry_step: bool = False
) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
    """Wrap `body` with tracing, step budget and failure->state translation.

    `retry_step=True` (workers): a failure bumps `attempts` so the supervisor can retry.
    Otherwise failure is terminal. GraphBubbleUp (the approval interrupt) is deliberately not
    caught: it must reach LangGraph.
    """

    async def node(state: AgentState) -> dict[str, Any]:
        budget = BudgetTracker(deps.limits, state.get("usage"))
        ctx = NodeContext(deps, budget, name)
        update: dict[str, Any]
        try:
            with deps.tracer.span(name, passthrough=(GraphBubbleUp,)):
                budget.charge_step()
                update = await body(ctx, state)
        except GraphBubbleUp:
            raise
        except BudgetExceeded as exc:
            deps.tracer.emit("budget_exceeded", node=name, metric=exc.metric)
            update = {"status": "budget_exceeded", "reason": str(exc)}
        except LoopDetected as exc:
            update = {"status": "loop_detected", "reason": str(exc)}
        except (StepFailed, ToolUnavailable) as exc:
            deps.tracer.emit("step_failed", node=name, error=str(exc))
            if retry_step:
                update = {"attempts": state.get("attempts", 0) + 1, "last_error": str(exc)}
            else:
                update = {"status": "failed", "reason": str(exc)}
        update["usage"] = budget.delta
        if ctx.flags:
            update["flags"] = ctx.flags
        return update

    return node
