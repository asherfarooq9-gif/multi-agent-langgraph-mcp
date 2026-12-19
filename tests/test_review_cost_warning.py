"""Regression tests for issues found in the staff security/code review."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest

from agentflow.config import Settings
from agentflow.tools.base import ToolResult

COUNT = ToolResult(ok=True, text=json.dumps({"rows": [{"value": 80}]}))


async def approve(_: dict[str, Any]) -> dict[str, Any]:
    return {"approved": True, "note": "ok"}


def test_real_provider_with_zero_prices_refuses_to_start() -> None:
    from agentflow.llm.factory import build_provider

    s = Settings(provider="openai", openai_api_key="sk-test", _env_file=None)  # type: ignore[arg-type,call-arg]
    with pytest.raises(ValueError, match="AGENTFLOW_ALLOW_ZERO_PRICE"):
        build_provider(s)


def test_zero_price_opt_in_starts_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    from agentflow.llm.factory import build_provider

    s = Settings(provider="openai", openai_api_key="sk-test", allow_zero_price=True, _env_file=None)  # type: ignore[arg-type,call-arg]
    with caplog.at_level(logging.WARNING, logger="agentflow"):
        build_provider(s)
    assert any("max_cost_usd" in r.message for r in caplog.records)


def test_real_provider_with_a_price_starts() -> None:
    from agentflow.llm.factory import build_provider

    s = Settings(provider="openai", openai_api_key="sk-test", price_in_per_mtok=1.0, _env_file=None)  # type: ignore[arg-type,call-arg]
    assert build_provider(s).name == "openai"
