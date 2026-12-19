"""Every model attempt is charged to the budget: SDK-internal retries are off and we own the loop."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import openai
import pytest

from agentflow.agents.common import NodeContext
from agentflow.budget import BudgetTracker
from agentflow.llm.anthropic_provider import AnthropicProvider
from agentflow.llm.base import LLMRequest, Message, TransientLLMError
from agentflow.llm.openai_provider import OpenAIProvider
from tests.conftest import make_deps

REQ = LLMRequest(purpose="x", system="s" * 300, messages=[Message(role="user", content="u" * 300)], max_tokens=50)
HTTPX_REQ = httpx.Request("POST", "https://example.invalid")


def _anthropic_ok(text: str = "ok") -> Any:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        model="m",
    )


def test_sdk_clients_do_not_retry_internally() -> None:
    a = AnthropicProvider("k", "m", timeout_s=5, price_in=1, price_out=1)
    o = OpenAIProvider("k", "m", timeout_s=5, price_in=1, price_out=1)
    assert a._client.max_retries == 0
    assert o._client.max_retries == 0


async def test_anthropic_transient_errors_become_transient_llm_error() -> None:
    async def create(**_: Any) -> Any:
        raise anthropic.APIConnectionError(request=HTTPX_REQ)

    p = AnthropicProvider("k", "m", timeout_s=5, price_in=1, price_out=1)
    p._client = SimpleNamespace(messages=SimpleNamespace(create=create))  # type: ignore[assignment]
    with pytest.raises(TransientLLMError):
        await p.complete(REQ)


async def test_anthropic_client_errors_are_not_retryable() -> None:
    async def create(**_: Any) -> Any:
        raise anthropic.BadRequestError("bad", response=httpx.Response(400, request=HTTPX_REQ), body=None)

    p = AnthropicProvider("k", "m", timeout_s=5, price_in=1, price_out=1)
    p._client = SimpleNamespace(messages=SimpleNamespace(create=create))  # type: ignore[assignment]
    with pytest.raises(anthropic.BadRequestError):
        await p.complete(REQ)


async def test_openai_rate_limit_is_transient() -> None:
    async def create(**_: Any) -> Any:
        raise openai.RateLimitError("slow down", response=httpx.Response(429, request=HTTPX_REQ), body=None)

    p = OpenAIProvider("k", "m", timeout_s=5, price_in=1, price_out=1)
    p._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))  # type: ignore[assignment]
    with pytest.raises(TransientLLMError):
        await p.complete(REQ)


class FlakyModel:
    """Fails transiently `fail_n` times, then answers. Records every attempt."""

    name = "flaky"

    def __init__(self, fail_n: int, exc: Exception | None = None) -> None:
        self.fail_n, self.attempts = fail_n, 0
        self.exc = exc or TransientLLMError("boom")

    async def complete(self, request: LLMRequest) -> Any:
        from agentflow.llm.base import LLMResponse

        self.attempts += 1
        if self.attempts <= self.fail_n:
            raise self.exc
        return LLMResponse(text="ok", input_tokens=10, output_tokens=5, cost_usd=0.0, model="m")


def _ctx(tmp_path: Path, model: Any, **kw: Any) -> NodeContext:
    deps, *_ = make_deps(tmp_path, {}, llm_retry_backoff_s=0.0, price_in_per_mtok=1000.0, **kw)
    deps.model = model
    return NodeContext(deps, BudgetTracker(deps.limits, None), "n")


async def test_retried_attempts_are_charged_to_the_budget(tmp_path: Path) -> None:
    model = FlakyModel(fail_n=2)
    ctx = _ctx(tmp_path, model)
    assert await ctx.ask("x", "s" * 300, [Message(role="user", content="u" * 300)]) == "ok"
    assert model.attempts == 3
    d = ctx.budget.delta
    assert d["llm_calls"] == 3  # two failed attempts + the success
    est_in = (300 + 300 + 2) // 3  # conservative chars/3 estimate per failed attempt
    assert d["input_tokens"] >= 10 + 2 * est_in
    assert d["cost_usd"] > 0  # failed attempts are priced too (price_in_per_mtok=1000)
    assert len(ctx.deps.tracer.of("llm_retry")) == 2


async def test_exhausted_retries_still_charge_every_attempt(tmp_path: Path) -> None:
    from agentflow.agents.common import StepFailed

    model = FlakyModel(fail_n=99)
    ctx = _ctx(tmp_path, model, llm_retries=2)
    with pytest.raises(StepFailed):
        await ctx.ask("x", "s", [Message(role="user", content="u")])
    assert model.attempts == 3 and ctx.budget.delta["llm_calls"] == 3 and ctx.budget.delta["input_tokens"] > 0


async def test_non_transient_error_is_not_retried(tmp_path: Path) -> None:
    from agentflow.agents.common import StepFailed

    model = FlakyModel(fail_n=99, exc=ValueError("nope"))
    ctx = _ctx(tmp_path, model)
    with pytest.raises(StepFailed):
        await ctx.ask("x", "s", [Message(role="user", content="u")])
    assert model.attempts == 1


async def test_retries_stop_when_the_budget_is_exhausted(tmp_path: Path) -> None:
    from agentflow.budget import BudgetExceeded

    model = FlakyModel(fail_n=99)
    ctx = _ctx(tmp_path, model, llm_retries=5, max_total_tokens=100)
    with pytest.raises(BudgetExceeded):
        await ctx.ask("x", "s" * 300, [Message(role="user", content="u" * 300)])
    assert model.attempts < 6  # the budget check before each attempt cut the loop short


async def test_openai_missing_usage_is_charged_a_conservative_estimate(caplog: pytest.LogCaptureFixture) -> None:
    async def create(**_: Any) -> Any:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="a" * 300))], usage=None, model="m"
        )

    p = OpenAIProvider("k", "m", timeout_s=5, price_in=1.0, price_out=1.0)
    p._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))  # type: ignore[assignment]
    with caplog.at_level(logging.WARNING, logger="agentflow"):
        resp = await p.complete(REQ)
    assert resp.input_tokens >= 600 // 4 and resp.output_tokens >= 300 // 4  # never 0
    assert resp.estimated is True and resp.cost_usd > 0
    assert any("usage" in r.message for r in caplog.records)
