"""Context management: count tokens, trim the history, compact old turns, page big results."""

from collections.abc import Callable
from typing import Any

from claude_lab.common.models import DEFAULT_MAX_TOKENS, DEFAULT_MODEL
from claude_lab.common.usage import CallUsage, UsageLedger
from claude_lab.errors import UnusableReplyError
from claude_lab.messages_api.basic import text_of
from claude_lab.messages_api.client import Client, send
from claude_lab.messages_api.resilience import DEFAULT_RETRY, RetryPolicy, call_with_retry

Messages = list[dict[str, Any]]
# Where a chat compacts itself: under the size from which Haiku costs five times as much.
COMPACT_AT_TOKENS = 80_000


def count_tokens(client: Client, *, model: str, messages: Messages, system: Any = None, tools: Any = None) -> int:
    """Exact token count from the API (free, no generation). The mock estimates."""
    kwargs: dict[str, Any] = {"model": model, "messages": messages}
    if system:
        kwargs["system"] = system
    if tools:
        kwargs["tools"] = tools
    return call_with_retry(lambda: client.messages.count_tokens(**kwargs), DEFAULT_RETRY).input_tokens


def split_turns(messages: Messages) -> list[Messages]:
    """Group messages into turns. A turn starts at a user message that is plain text, so a
    tool_use is never separated from its tool_result."""

    def starts_turn(m: dict[str, Any]) -> bool:
        c = m["content"]
        return m["role"] == "user" and (isinstance(c, str) or not any(b.get("type") == "tool_result" for b in c))

    turns: list[Messages] = []
    for m in messages:
        if starts_turn(m) or not turns:
            turns.append([])
        turns[-1].append(m)
    return turns


def drop_thinking(messages: Messages) -> Messages:
    """Remove thinking blocks. They are only valid after the exact messages that preceded them, so a
    history whose start was cut or replaced must not send them back (the API can answer 400)."""
    out = []
    for m in messages:
        if isinstance(m["content"], list):
            content = [b for b in m["content"] if b.get("type") not in ("thinking", "redacted_thinking")]
            if not content:
                continue
            m = {**m, "content": content}
        out.append(m)
    return out


def fit_history(messages: Messages, budget: int, count: Callable[[Messages], int]) -> Messages:
    """Drop the oldest turns until the history fits the token budget. The newest turn always stays."""
    turns = split_turns(messages)
    while len(turns) > 1 and count([m for t in turns for m in t]) > budget:
        turns.pop(0)
    kept = [m for t in turns for m in t]
    return kept if len(kept) == len(messages) else drop_thinking(kept)


def compact(
    client: Client,
    messages: Messages,
    *,
    model: str = DEFAULT_MODEL,
    keep_last_turns: int = 2,
    tools: list[dict[str, Any]] | None = None,
    retry: RetryPolicy = DEFAULT_RETRY,
    ledger: UsageLedger | None = None,
) -> Messages:
    """Replace old turns with a model-written summary and keep the recent turns word for word.

    `tools` are the definitions the conversation used: the API rejects tool blocks without them.
    Raises UnusableReplyError instead of dropping history for a refused, cut off or empty summary.
    """
    turns = split_turns(messages)
    if len(turns) <= keep_last_turns:
        return messages
    old = drop_thinking([m for t in turns[:-keep_last_turns] for m in t])
    recent = drop_thinking([m for t in turns[-keep_last_turns:] for m in t])
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": DEFAULT_MAX_TOKENS,
        "system": "Summarize the conversation for your own later use. Keep decisions, facts, names, open tasks.",
        "messages": [*old, {"role": "user", "content": "Write the summary now."}],
    }
    if tools:
        request |= {"tools": tools, "tool_choice": {"type": "none"}}
    message = call_with_retry(lambda: send(client, request, ledger), retry)
    if ledger is not None:
        ledger.add(CallUsage.from_message(model, message))
    summary = text_of(message)
    if message.stop_reason != "end_turn" or not summary.strip():
        raise UnusableReplyError(f"No usable summary (stop reason {message.stop_reason}); the history was kept.")
    return [
        {
            "role": "user",
            "content": f"<summary_of_earlier_conversation>\n{summary}\n</summary_of_earlier_conversation>",
        },
        {"role": "assistant", "content": "Understood. I will continue from that summary."},
        *recent,
    ]


def paginate(items: list[Any], page: int = 1, size: int = 20) -> dict[str, Any]:
    """A page of a long list, with the next page number. Tools return pages so one call never floods the context."""
    start = (page - 1) * size
    chunk = items[start : start + size]
    return {
        "items": chunk,
        "page": page,
        "total": len(items),
        "next_page": page + 1 if start + size < len(items) else None,
    }
