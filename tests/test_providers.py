"""Real-provider adapters with the SDK client replaced by a stub.

This checks OUR request building and response parsing against the SDK's response *shape*. It does
not prove the real APIs accept the call: that needs keys and network (untested here).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from agentflow.llm.anthropic_provider import AnthropicProvider
from agentflow.llm.base import LLMRequest, Message
from agentflow.llm.openai_provider import OpenAIProvider

REQ = LLMRequest(purpose="x", system="sys", messages=[Message(role="user", content="hi")], max_tokens=50)


async def test_anthropic_adapter_parses_text_and_usage() -> None:
    seen: dict[str, Any] = {}

    async def create(**kw: Any) -> Any:
        seen.update(kw)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="a"),
                SimpleNamespace(type="tool_use"),
                SimpleNamespace(type="text", text="b"),
            ],
            usage=SimpleNamespace(input_tokens=1_000_000, output_tokens=500_000),
            model="claude-x",
        )

    p = AnthropicProvider("k", "claude-x", timeout_s=5, price_in=3.0, price_out=15.0)
    p._client = SimpleNamespace(messages=SimpleNamespace(create=create))  # type: ignore[assignment]
    resp = await p.complete(REQ)
    assert resp.text == "ab" and resp.input_tokens == 1_000_000
    assert resp.cost_usd == 3.0 + 7.5
    assert (
        seen["system"] == "sys" and seen["messages"] == [{"role": "user", "content": "hi"}] and seen["max_tokens"] == 50
    )


async def test_openai_adapter_parses_text_and_usage() -> None:
    seen: dict[str, Any] = {}

    async def create(**kw: Any) -> Any:
        seen.update(kw)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="out"))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            model="gpt-x",
        )

    p = OpenAIProvider("k", "gpt-x", timeout_s=5, price_in=0.0, price_out=0.0)
    p._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))  # type: ignore[assignment]
    resp = await p.complete(REQ)
    assert resp.text == "out" and (resp.input_tokens, resp.output_tokens) == (10, 5)
    assert seen["messages"][0] == {"role": "system", "content": "sys"}


async def test_openai_adapter_handles_missing_usage_and_content() -> None:
    async def create(**kw: Any) -> Any:
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))], usage=None, model="m")

    p = OpenAIProvider("k", "m", timeout_s=5, price_in=1.0, price_out=1.0)
    p._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))  # type: ignore[assignment]
    resp = await p.complete(REQ)
    assert resp.text == "" and resp.input_tokens > 0 and resp.estimated  # missing usage is charged, not free


def test_factory_builds_real_providers_with_keys() -> None:
    from agentflow.config import Settings
    from agentflow.llm.factory import build_provider

    a = build_provider(Settings(provider="anthropic", ANTHROPIC_API_KEY="k", price_in_per_mtok=1, _env_file=None))  # type: ignore[call-arg]
    o = build_provider(
        Settings(provider="openai", OPENAI_API_KEY="k", model="gpt-x", allow_zero_price=True, _env_file=None)
    )  # type: ignore[call-arg]
    assert (a.name, o.name) == ("anthropic", "openai")
