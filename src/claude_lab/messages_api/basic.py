"""A multi-turn conversation over messages.create: system prompt, history, stop reasons, thinking."""

import time
from dataclasses import dataclass, field
from typing import Any

from anthropic.types import Message

from claude_lab.common.models import DEFAULT_MAX_TOKENS, DEFAULT_MODEL
from claude_lab.common.prompts import SystemPrompt
from claude_lab.common.usage import CallUsage, UsageLedger
from claude_lab.messages_api.client import Client, send
from claude_lab.messages_api.events import Emit, LoopEvent, done_event, no_emit, retry_notifier
from claude_lab.messages_api.resilience import RetryPolicy, call_with_fallback


def text_of(message: Message) -> str:
    """All text blocks of a reply, joined. Thinking and tool blocks are skipped."""
    return "".join(b.text for b in message.content if b.type == "text")


def as_param(message: Message) -> dict[str, Any]:
    """An assistant reply as a request message. Blocks are sent back unchanged (thinking needs that)."""
    return {"role": "assistant", "content": [b.model_dump(by_alias=True, exclude_none=True) for b in message.content]}


@dataclass
class Reply:
    text: str
    message: Message
    usage: CallUsage
    model: str

    @property
    def stop_reason(self) -> str | None:
        return self.message.stop_reason

    @property
    def refused(self) -> bool:
        return self.message.stop_reason == "refusal"

    @property
    def truncated(self) -> bool:
        return self.message.stop_reason in ("max_tokens", "model_context_window_exceeded")


@dataclass
class Assistant:
    """Keeps the history, so each ask() continues the conversation.

    The API is stateless: every request carries the whole conversation. Cost grows with
    its length, which is why context.py can trim or compact it.
    """

    client: Client
    model: str = DEFAULT_MODEL
    system: str | SystemPrompt | None = None
    max_tokens: int = DEFAULT_MAX_TOKENS
    effort: str | None = None  # how much to think: low, medium, high, xhigh, max; None is the model's default
    stop_sequences: list[str] | None = None
    fallback_models: tuple[str, ...] = ()
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    ledger: UsageLedger = field(default_factory=UsageLedger)
    history: list[dict[str, Any]] = field(default_factory=list)
    on_event: Emit = no_emit  # live progress: the CLI prints these

    def request(self, messages: list[dict[str, Any]], model: str) -> dict[str, Any]:
        req: dict[str, Any] = {"model": model, "max_tokens": self.max_tokens, "messages": messages}
        if self.system:
            req["system"] = self.system.render() if isinstance(self.system, SystemPrompt) else self.system
        if self.stop_sequences:
            req["stop_sequences"] = self.stop_sequences
        if self.effort:  # current models think adaptively; a fixed budget_tokens is a 400
            req["output_config"] = {"effort": self.effort}
        if len(messages) > 1:  # a follow-up resends the conversation: read the repeated part from the cache
            req["cache_control"] = {"type": "ephemeral"}
        return req

    def ask(self, content: str | list[dict[str, Any]], *, auto_continue: int = 0) -> Reply:
        """Send one user turn. With auto_continue=N a reply cut off by max_tokens is continued up to N times.

        A turn that fails or is refused, also while continuing, leaves the history as it was before.
        """
        mark = len(self.history)
        self.history.append({"role": "user", "content": content})
        try:
            reply = self._call()
            text = reply.text
            for _ in range(auto_continue):
                if reply.stop_reason != "max_tokens":  # a full context window has no room to continue in
                    break
                self.on_event(LoopEvent("note", "reply cut off at max_tokens, asking it to continue"))
                self.history.append({"role": "user", "content": "Continue exactly where you stopped."})
                reply = self._call()
                text += reply.text
        except BaseException:
            del self.history[mark:]
            raise
        if reply.refused:
            del self.history[mark:]
            self.on_event(LoopEvent("note", "the model refused; this turn was dropped from the history", True))
            return reply
        if reply.truncated:
            self.on_event(
                LoopEvent("note", f"reply cut off ({reply.stop_reason}); raise max_tokens or use auto_continue")
            )
        return Reply(text, reply.message, reply.usage, reply.model)

    def _call(self) -> Reply:
        """One request over the whole history, with retries and fallback models. Records the reply."""
        self.on_event(LoopEvent("turn", f"asking {self.model}, {len(self.history)} message(s) in context"))
        started = time.monotonic()
        message, model = call_with_fallback(
            lambda m: send(self.client, self.request(self.history, m), self.ledger),
            [self.model, *self.fallback_models],
            self.retry,
            notify=retry_notifier(self.on_event),
        )
        self.history.append(as_param(message))
        usage = CallUsage.from_message(model, message)
        self.ledger.add(usage)
        self.on_event(done_event(UsageLedger([usage]), started))
        return Reply(text_of(message), message, usage, model)
