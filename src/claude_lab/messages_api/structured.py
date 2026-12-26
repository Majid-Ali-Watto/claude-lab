"""Structured output: get a Pydantic object back, not free text.

Two ways, both with validation and a feedback retry:
  extract_json_schema  the model is constrained to a JSON schema (output_config.format)
  extract_with_tool    the model is told to call a strict tool whose input is the schema
                       (not forced with tool_choice: Sonnet, Opus and Fable answer that with a 400)
A constrained reply is still checked, because a schema fixes the shape, not the meaning.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from anthropic import transform_schema
from anthropic.types import Message
from pydantic import BaseModel, ValidationError

from claude_lab.common.models import DEFAULT_MAX_TOKENS, DEFAULT_MODEL
from claude_lab.common.usage import CallUsage, UsageLedger
from claude_lab.errors import ValidationFailedError
from claude_lab.messages_api.basic import as_param, text_of
from claude_lab.messages_api.client import Client, send
from claude_lab.messages_api.events import Emit, LoopEvent, no_emit, retry_notifier
from claude_lab.messages_api.resilience import DEFAULT_RETRY, RetryPolicy, call_with_retry

UNUSABLE_STOPS = ("max_tokens", "model_context_window_exceeded", "refusal", "schema_enforcement_failed")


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
    ledger: UsageLedger | None,
) -> Extracted[M]:
    ledger = ledger if ledger is not None else UsageLedger()
    messages = list(request["messages"])
    error = ""
    for attempt in range(1, max_attempts + 1):
        emit(LoopEvent("turn", f"attempt {attempt}/{max_attempts}: asking {request['model']} for {cls.__name__}"))
        message = call_with_retry(
            partial(send, client, {**request, "messages": messages}, ledger), retry, notify=retry_notifier(emit)
        )
        ledger.add(CallUsage.from_message(request["model"], message))
        if message.stop_reason in UNUSABLE_STOPS:
            raise ValidationFailedError(f"Model stopped with {message.stop_reason}; no usable output.")
        try:
            raw = read(message)
            value = cls.model_validate_json(raw) if isinstance(raw, str) else cls.model_validate(raw)
            return Extracted(value, attempt, ledger)
        except (ValidationError, ValueError) as exc:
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
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_attempts: int = 3,
    retry: RetryPolicy = DEFAULT_RETRY,
    on_event: Emit = no_emit,
    ledger: UsageLedger | None = None,
) -> Extracted[M]:
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        "output_config": {"format": {"type": "json_schema", "schema": transform_schema(cls)}},
    }
    if system:
        request["system"] = system

    def feedback(message: Message, error: str) -> list[dict[str, Any]]:
        return [
            as_param(message),
            {"role": "user", "content": f"That failed validation: {error}\nReturn corrected JSON."},
        ]

    return _extract(client, cls, request, lambda m: text_of(m), feedback, max_attempts, retry, on_event, ledger)


def extract_with_tool[M: BaseModel](
    client: Client,
    cls: type[M],
    prompt: str,
    *,
    system: str | None = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_attempts: int = 3,
    retry: RetryPolicy = DEFAULT_RETRY,
    on_event: Emit = no_emit,
    ledger: UsageLedger | None = None,
) -> Extracted[M]:
    tool_name = f"record_{cls.__name__.lower()}"
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        "tools": [
            {
                "name": tool_name,
                "description": f"Record the {cls.__name__}.",
                "input_schema": transform_schema(cls),
                "strict": True,
            }
        ],
        "system": "\n\n".join(filter(None, [system, f"Always answer by calling the {tool_name} tool once."])),
    }

    def read(message: Message) -> dict:
        call = next((b for b in message.content if b.type == "tool_use"), None)
        if call is None:
            raise ValueError(f"the {tool_name} tool was not called")
        return call.input

    def feedback(message: Message, error: str) -> list[dict[str, Any]]:
        results = [
            {"type": "tool_result", "tool_use_id": b.id, "is_error": True, "content": f"Invalid: {error}"}
            for b in message.content
            if b.type == "tool_use"
        ]  # every call needs a result
        return [as_param(message), {"role": "user", "content": results or f"That failed: {error}"}]

    return _extract(client, cls, request, read, feedback, max_attempts, retry, on_event, ledger)


def parse_json_text(text: str) -> Any:
    """Parse JSON from a reply made without a schema: bare, in a code fence, or with prose around it.

    Takes the longest JSON object or array in the text. Validate the result: it can be the wrong one.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        found = []
        for start in (m.start() for m in re.finditer(r"[{\[]", text)):
            try:
                value, end = json.JSONDecoder().raw_decode(text, start)
            except json.JSONDecodeError:
                continue
            found.append((end - start, value))
        if not found:
            raise
        return max(found, key=lambda f: f[0])[1]
