"""Structured JSON tracing.

Every node, model call, tool call, routing decision and approval emits one JSON line. Events are
kept in memory (for tests/demo) and sent to the `agentflow.trace` logger (for real deployments).
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger("agentflow.trace")


class Tracer:
    def __init__(self, run_id: str | None = None) -> None:
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.events: list[dict[str, Any]] = []

    def emit(self, event: str, **fields: Any) -> None:
        record = {"ts": round(time.time(), 3), "run_id": self.run_id, "event": event, **fields}
        self.events.append(record)
        logger.info(json.dumps(record, default=str, sort_keys=True))

    @contextmanager
    def span(self, node: str, passthrough: tuple[type[BaseException], ...] = ()) -> Iterator[None]:
        """Emit node_start/node_end with duration; node_end carries the error type on failure.

        `passthrough` exceptions are control flow (e.g. the approval interrupt), recorded as
        `interrupted` rather than as errors.
        """
        start = time.perf_counter()
        self.emit("node_start", node=node)
        try:
            yield
        except passthrough:
            self.emit("node_end", node=node, ok=True, interrupted=True, ms=_ms(start))
            raise
        except BaseException as exc:
            self.emit("node_end", node=node, ok=False, error=type(exc).__name__, ms=_ms(start))
            raise
        self.emit("node_end", node=node, ok=True, ms=_ms(start))

    def of(self, event: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["event"] == event]

    def totals(self) -> dict[str, Any]:
        llm = self.of("llm_call")
        retries = self.of("llm_retry")  # failed attempts are billed too
        return {
            "llm_calls": len(llm) + len(retries),
            "tool_calls": len(self.of("tool_call")),
            "input_tokens": sum(e["input_tokens"] for e in llm + retries),
            "output_tokens": sum(e["output_tokens"] for e in llm),
            "cost_usd": round(sum(e["cost_usd"] for e in llm + retries), 6),
        }


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)
