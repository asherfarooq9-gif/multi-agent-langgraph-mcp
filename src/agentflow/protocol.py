"""The JSON text protocol agents use to talk to the model, with strict validation.

Model output is untrusted too: it is parsed into closed pydantic models (extra fields forbidden),
so a malformed or over-eager reply becomes a handled `MalformedOutput`, never a crash or an
unvalidated tool call.
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

MAX_ANSWER_CHARS = 4000


class MalformedOutput(ValueError):
    """The model reply did not match the expected shape."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolAction(_Strict):
    action: Literal["tool"]
    tool: str = Field(min_length=1, max_length=64)
    args: dict[str, Any] = Field(default_factory=dict)


class FinalAction(_Strict):
    action: Literal["final"]
    answer: str = Field(min_length=1, max_length=MAX_ANSWER_CHARS)


Action = Annotated[ToolAction | FinalAction, Field(discriminator="action")]
_ACTION = TypeAdapter(Action)


class PlanStepModel(_Strict):
    worker: Literal["researcher", "analyst"]
    instruction: str = Field(min_length=1, max_length=500)


class PlanModel(_Strict):
    steps: list[PlanStepModel] = Field(min_length=1)


class ReviewModel(_Strict):
    verdict: Literal["approve", "revise"]
    feedback: str = Field(default="", max_length=1000)


T = TypeVar("T", bound=BaseModel)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str) -> Any:
    """Decode the first JSON object in `text`, tolerating a code fence or chatter around it."""
    cleaned = _FENCE.sub("", text.strip())
    start = cleaned.find("{")
    if start < 0:
        raise MalformedOutput("no JSON object found")
    try:
        obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    except json.JSONDecodeError as exc:
        raise MalformedOutput(f"invalid JSON: {exc.msg}") from exc
    return obj


def parse_model(text: str, model: type[T]) -> T:
    try:
        return model.model_validate(extract_json(text))
    except ValidationError as exc:
        raise MalformedOutput(_short(exc)) from exc


def parse_action(text: str) -> ToolAction | FinalAction:
    try:
        return _ACTION.validate_python(extract_json(text))
    except ValidationError as exc:
        raise MalformedOutput(_short(exc)) from exc


def parse_draft(text: str) -> str:
    draft = text.strip()
    if not draft:
        raise MalformedOutput("empty draft")
    if len(draft) > MAX_ANSWER_CHARS:
        raise MalformedOutput(f"draft longer than {MAX_ANSWER_CHARS} chars")
    return draft


def _short(exc: ValidationError) -> str:
    first = exc.errors()[0]
    return f"{'.'.join(str(p) for p in first['loc'])}: {first['msg']}"
