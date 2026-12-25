"""Tool use: tool definitions, safe execution and the loop that runs them.

The loop is the core of every agent: call the model, run the tools it asks for, send the
results back, repeat until it answers in plain text.
"""

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from pydantic import BaseModel, ValidationError

from claude_lab.approvals import Approvals
from claude_lab.common.models import DEFAULT_MAX_TOKENS, DEFAULT_MODEL
from claude_lab.common.safety import redact, truncate_middle, wrap_untrusted
from claude_lab.common.usage import CallUsage, UsageLedger
from claude_lab.errors import LoopLimitError, UnusableReplyError
from claude_lab.messages_api.basic import as_param, text_of
from claude_lab.messages_api.client import Client, send
from claude_lab.messages_api.events import Emit, LoopEvent, done_event, no_emit, retry_notifier
from claude_lab.messages_api.resilience import DEFAULT_RETRY, RetryPolicy, call_with_retry


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[Any], Any]
    read_only: bool = True  # tools that change something need approval

    def definition(self) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return {"name": self.name, "description": self.description, "input_schema": schema}


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class ToolOutcome:
    content: str
    is_error: bool = False


Approver = Callable[[ToolCall, Tool], bool]


def approve_with(approvals: Approvals) -> Approver:
    """Only tools that change something get here, so each one counts as an edit."""
    return lambda call, tool: approvals.refusal(call.name, call.input, is_edit=True) is None


class ToolRegistry:
    def __init__(self, tools: list[Tool], *, max_output_chars: int = 4000):
        self._tools = {t.name: t for t in tools}
        self.max_output_chars = max_output_chars

    def definitions(self) -> list[dict[str, Any]]:
        return [t.definition() for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def is_read_only(self, name: str) -> bool:
        tool = self._tools.get(name)
        return bool(tool and tool.read_only)

    def execute(self, call: ToolCall, approve: Approver | None = None) -> ToolOutcome:
        """Run one call. Every failure becomes an error result the model can read and react to."""
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolOutcome(f"Unknown tool {call.name!r}. Available: {', '.join(self._tools)}", True)
        try:
            args = tool.input_model.model_validate(call.input)
        except ValidationError as exc:
            return ToolOutcome(f"Invalid input: {exc.errors(include_url=False, include_input=False)}", True)
        if not tool.read_only and not (approve and approve(call, tool)):
            return ToolOutcome(f"{call.name} changes data and was not approved.", True)
        try:
            result = tool.handler(args)
        except Exception as exc:  # a tool must never crash the loop
            return ToolOutcome(redact(f"{type(exc).__name__}: {exc}"), True)
        text = result if isinstance(result, str) else json.dumps(result, default=str)
        text = truncate_middle(redact(text), self.max_output_chars)
        return ToolOutcome(wrap_untrusted("tool_output", text))


@dataclass
class LoopResult:
    text: str
    messages: list[dict[str, Any]]
    turns: int
    tool_calls: list[ToolCall] = field(default_factory=list)
    ledger: UsageLedger = field(default_factory=UsageLedger)


def run_tool_loop(
    client: Client,
    registry: ToolRegistry,
    prompt: str | list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    system: str | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_turns: int = 8,
    approve: Approver | None = None,
    first_tool_choice: dict[str, Any] | None = None,
    retry: RetryPolicy = DEFAULT_RETRY,
    ledger: UsageLedger | None = None,
    on_event: Emit | None = None,
    history: list[dict[str, Any]] | None = None,
    server_tools: list[dict[str, Any]] | None = None,
    effort: str | None = None,
) -> LoopResult:
    """Loop until the model stops asking for tools. Raises LoopLimitError after max_turns, and
    UnusableReplyError for a refusal or a reply cut off inside a tool call (its input is incomplete).

    first_tool_choice forces a tool on the first turn only: forcing it on every turn would never end.
    Of the catalog only Haiku accepts a forced tool; the others answer 400.
    server_tools run at Anthropic (see server_tools.py); only the registry's tools run here.
    `history` makes it a chat: the turn is appended to that list in place, and cut back off it if the loop fails.
    """
    ledger = ledger if ledger is not None else UsageLedger()
    emit = on_event or no_emit
    notify = retry_notifier(emit)
    started, first_call = time.monotonic(), len(ledger.calls)
    messages = history if history is not None else []
    mark = len(messages)
    messages.append({"role": "user", "content": prompt})
    calls: list[ToolCall] = []
    container: str | None = None
    try:
        for turn in range(1, max_turns + 1):
            request: dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": messages,
                "tools": [*(server_tools or []), *registry.definitions()],
                "cache_control": {"type": "ephemeral"},  # each turn resends the whole prefix: read it from the cache
            }
            if system:
                request["system"] = system
            if effort:
                request["output_config"] = {"effort": effort}
            if container:
                request["container"] = container
            if turn == 1 and first_tool_choice:
                request["tool_choice"] = first_tool_choice
            emit(LoopEvent("turn", f"turn {turn}: asking {model}"))
            message = call_with_retry(partial(send, client, request, ledger), retry, notify=notify)
            ledger.add(CallUsage.from_message(model, message))
            if message.container:  # where server tools run their code: the next request has to go on in it
                container = message.container.id
            messages.append(as_param(message))

            if message.stop_reason == "pause_turn":  # a server-side tool is still working: send it back as is
                continue
            if message.stop_reason != "tool_use":
                cut_call = any(b.type == "tool_use" for b in message.content)
                if cut_call or message.stop_reason in ("refusal", "schema_enforcement_failed"):
                    raise UnusableReplyError(f"Model stopped with {message.stop_reason}; no usable reply.")
                if message.stop_reason in ("max_tokens", "model_context_window_exceeded"):
                    emit(LoopEvent("note", f"reply cut off ({message.stop_reason}); raise max_tokens", True))
                emit(LoopEvent("answer", text_of(message)))
                emit(done_event(UsageLedger(ledger.calls[first_call:]), started, turns=turn))
                return LoopResult(text_of(message), messages, turn, calls, ledger)

            requested = [ToolCall(b.id, b.name, b.input) for b in message.content if b.type == "tool_use"]
            calls.extend(requested)
            for c in requested:
                emit(LoopEvent("tool_call", f"{c.name}({json.dumps(c.input)[:100]})"))
            outcomes = _run_batch(registry, requested, approve)
            for o in outcomes:
                emit(LoopEvent("tool_result", " ".join(o.content.split())[:100], o.is_error))
            # All results go back in ONE user message, tool_result blocks first.
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": c.id, "content": o.content, "is_error": o.is_error}
                        for c, o in zip(requested, outcomes, strict=True)
                    ],
                }
            )
        raise LoopLimitError(f"No final answer after {max_turns} turns.")
    except BaseException:
        del messages[mark:]  # no dangling tool_use block that would make the next request invalid
        raise


def _run_batch(registry: ToolRegistry, calls: list[ToolCall], approve: Approver | None) -> list[ToolOutcome]:
    """Independent read-only calls run in parallel; anything that writes runs one at a time."""
    if len(calls) > 1 and all(registry.is_read_only(c.name) for c in calls):
        with ThreadPoolExecutor(max_workers=min(len(calls), 4)) as pool:
            return list(pool.map(lambda c: registry.execute(c, approve), calls))
    return [registry.execute(c, approve) for c in calls]
