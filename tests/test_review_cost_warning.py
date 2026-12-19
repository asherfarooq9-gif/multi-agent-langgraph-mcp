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


def test_real_provider_without_prices_warns_cost_cap_is_inert(caplog: pytest.LogCaptureFixture) -> None:
    from agentflow.llm.factory import build_provider

    s = Settings(provider="openai", openai_api_key="sk-test")  # type: ignore[arg-type]
    with caplog.at_level(logging.WARNING, logger="agentflow"):
        build_provider(s)
    assert any("max_cost_usd" in r.message for r in caplog.records)
