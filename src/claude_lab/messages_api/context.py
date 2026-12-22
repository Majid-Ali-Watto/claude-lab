"""Context management: count tokens, trim the history, compact old turns, page big results."""

from collections.abc import Callable
from typing import Any

from claude_lab.common.models import DEFAULT_MODEL
from claude_lab.messages_api.basic import text_of
from claude_lab.messages_api.client import Client
from claude_lab.messages_api.resilience import DEFAULT_RETRY, RetryPolicy, call_with_retry

Messages = list[dict[str, Any]]


def count_tokens(client: Client, *, model: str, messages: Messages, system: Any = None, tools: Any = None) -> int:
    """Exact token count from the API (free, no generation). The mock estimates."""
    kwargs: dict[str, Any] = {"model": model, "messages": messages}
    if system:
        kwargs["system"] = system
    if tools:
        kwargs["tools"] = tools
    return client.messages.count_tokens(**kwargs).input_tokens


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


def fit_history(messages: Messages, budget: int, count: Callable[[Messages], int]) -> Messages:
    """Drop the oldest turns until the history fits the token budget. The newest turn always stays."""
    turns = split_turns(messages)
    while len(turns) > 1 and count([m for t in turns for m in t]) > budget:
        turns.pop(0)
    return [m for t in turns for m in t]


def compact(
    client: Client,
    messages: Messages,
    *,
    model: str = DEFAULT_MODEL,
    keep_last_turns: int = 2,
    retry: RetryPolicy = DEFAULT_RETRY,
) -> Messages:
    """Replace old turns with a model-written summary and keep the recent turns word for word."""
    turns = split_turns(messages)
    if len(turns) <= keep_last_turns:
        return messages
    old = [m for t in turns[:-keep_last_turns] for m in t]
    recent = [m for t in turns[-keep_last_turns:] for m in t]
    request = {
        "model": model,
        "max_tokens": 800,
        "system": "Summarize the conversation for your own later use. Keep decisions, facts, names, open tasks.",
        "messages": [*old, {"role": "user", "content": "Write the summary now."}],
    }
    summary = text_of(call_with_retry(lambda: client.messages.create(**request), retry))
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
