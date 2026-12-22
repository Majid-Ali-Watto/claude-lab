"""Structured output: get a Pydantic object back, not free text.

Two ways, both with validation and a feedback retry:
  extract_json_schema  the model is constrained to a JSON schema (output_config.format)
  extract_with_tool    the model must call a tool whose input is the schema (works everywhere)
A constrained reply is still checked, because a schema fixes the shape, not the meaning.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from anthropic.types import Message
from pydantic import BaseModel, ValidationError

from claude_lab.common.models import DEFAULT_MODEL
from claude_lab.common.usage import CallUsage, UsageLedger
from claude_lab.errors import ValidationFailedError
from claude_lab.messages_api.basic import as_param, text_of
from claude_lab.messages_api.client import Client
from claude_lab.messages_api.events import Emit, LoopEvent, no_emit, retry_notifier
from claude_lab.messages_api.resilience import DEFAULT_RETRY, RetryPolicy, call_with_retry


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The model's JSON schema with additionalProperties=false on every object, as structured output needs."""

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                node.setdefault("additionalProperties", False)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    schema = model.model_json_schema()
    walk(schema)
    return schema


@dataclass
class Extracted[M: BaseModel]:
    value: M
    attempts: int
    ledger: UsageLedger = field(default_factory=UsageLedger)


def _extract[M: BaseModel](
    client: Client,
    cls: type[M],
    request: dict[str, Any],
    read: Callable[[Message], Any],
    feedback: Callable[[Message, str], list[dict[str, Any]]],
    max_attempts: int,
    retry: RetryPolicy,
    emit: Emit,
) -> Extracted[M]:
    ledger = UsageLedger()
    messages = list(request["messages"])
    error = ""
    for attempt in range(1, max_attempts + 1):
        emit(LoopEvent("turn", f"attempt {attempt}/{max_attempts}: asking {request['model']} for {cls.__name__}"))
        message = call_with_retry(
            lambda m=messages: client.messages.create(**{**request, "messages": m}), retry, notify=retry_notifier(emit)
        )
        ledger.add(CallUsage.from_api(request["model"], message.usage))
        if message.stop_reason in ("max_tokens", "refusal", "schema_enforcement_failed"):
            raise ValidationFailedError(f"Model stopped with {message.stop_reason}; no usable output.")
        try:
            raw = read(message)
            value = cls.model_validate_json(raw) if isinstance(raw, str) else cls.model_validate(raw)
            return Extracted(value, attempt, ledger)
        except (ValidationError, ValueError, StopIteration) as exc:
            error = str(exc)
            emit(LoopEvent("note", f"validation failed, sending the error back: {' '.join(error.split())[:120]}", True))
            messages = [*messages, *feedback(message, error)]  # show the model what was wrong
    raise ValidationFailedError(f"Still invalid after {max_attempts} attempts: {error[:300]}")


def extract_json_schema[M: BaseModel](
    client: Client,
    cls: type[M],
    prompt: str,
    *,
    system: str | None = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 1024,
    max_attempts: int = 3,
    retry: RetryPolicy = DEFAULT_RETRY,
    on_event: Emit = no_emit,
) -> Extracted[M]:
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        "output_config": {"format": {"type": "json_schema", "schema": strict_schema(cls)}},
    }
    if system:
        request["system"] = system

    def feedback(message: Message, error: str) -> list[dict[str, Any]]:
        return [
            as_param(message),
            {"role": "user", "content": f"That failed validation: {error}\nReturn corrected JSON."},
        ]

    return _extract(client, cls, request, lambda m: text_of(m), feedback, max_attempts, retry, on_event)


def extract_with_tool[M: BaseModel](
    client: Client,
    cls: type[M],
    prompt: str,
    *,
    system: str | None = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 1024,
    max_attempts: int = 3,
    retry: RetryPolicy = DEFAULT_RETRY,
    on_event: Emit = no_emit,
) -> Extracted[M]:
    tool_name = f"record_{cls.__name__.lower()}"
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        "tools": [
            {"name": tool_name, "description": f"Record the {cls.__name__}.", "input_schema": strict_schema(cls)}
        ],
        "tool_choice": {"type": "tool", "name": tool_name},  # forced: the reply is always a tool call
    }
    if system:
        request["system"] = system

    def read(message: Message) -> dict:
        return next(b.input for b in message.content if b.type == "tool_use")

    def feedback(message: Message, error: str) -> list[dict[str, Any]]:
        tool_use = next(b for b in message.content if b.type == "tool_use")
        result = {"type": "tool_result", "tool_use_id": tool_use.id, "is_error": True, "content": f"Invalid: {error}"}
        return [as_param(message), {"role": "user", "content": [result]}]

    return _extract(client, cls, request, read, feedback, max_attempts, retry, on_event)


def parse_json_text(text: str) -> Any:
    """Parse JSON that may be wrapped in a code fence, for models used without a schema."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(text)
