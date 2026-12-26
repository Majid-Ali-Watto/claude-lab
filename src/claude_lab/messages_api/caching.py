"""Prompt caching: pay a tenth of the input price or less for a prompt prefix that repeats.

The cache works on prefixes in the order tools, system, messages. A cache_control marker
caches everything up to and including its block, so put stable content first (instructions,
documents) and the changing question last. A prefix below the model's minimum length is not
cached, and an entry expires after 5 minutes (or 1 hour with ttl="1h") unless it is used again.

Parts that change at a different pace get a marker each (layered_request). With one marker after the document,
a new document would also write the tools and instructions again.
"""

from dataclasses import dataclass
from functools import partial
from typing import Any

from claude_lab.common.models import DEFAULT_MAX_TOKENS, DEFAULT_MODEL, get_model
from claude_lab.common.usage import CallUsage, UsageLedger
from claude_lab.errors import InputError
from claude_lab.messages_api.basic import Reply, text_of
from claude_lab.messages_api.client import Client, send
from claude_lab.messages_api.events import Emit, LoopEvent, no_emit, retry_notifier
from claude_lab.messages_api.resilience import DEFAULT_RETRY, RetryPolicy, call_with_retry


def cache_marker(ttl: str | None = None) -> dict[str, str]:
    return {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}


def cached_system(*stable_blocks: str, ttl: str | None = None) -> list[dict[str, Any]]:
    """System blocks with the cache marker on the last one, so all of them are cached."""
    blocks: list[dict[str, Any]] = [{"type": "text", "text": t} for t in stable_blocks]
    blocks[-1]["cache_control"] = cache_marker(ttl)
    return blocks


def layered_request(
    *,
    model: str,
    instructions: str,
    document: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    shared_ttl: str | None = None,
    document_ttl: str | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    """Three cache layers, from the slowest to the fastest changing:

    1. tools and instructions   the same for everybody
    2. the document             the same for one customer
    3. the conversation         grows every turn; the top-level marker moves along with it

    A longer time must come before a shorter one: shared_ttl="1h" with a 5-minute document is fine, not the reverse.
    """
    if document_ttl == "1h" and shared_ttl != "1h":
        raise InputError("A 1-hour cache layer cannot come after a 5-minute one.")
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": [
            *cached_system(instructions, ttl=shared_ttl),
            *cached_system(f"<document>\n{document}\n</document>", ttl=document_ttl),
        ],
        "messages": messages,
        "cache_control": cache_marker(),
    }
    return {**request, "tools": tools} if tools else request


@dataclass(frozen=True)
class CacheReport:
    read_tokens: int
    written_tokens: int
    uncached_tokens: int
    saved_usd: float | None  # None for a model without a known price

    @property
    def hit(self) -> bool:
        return self.read_tokens > 0


def cache_report(usage: CallUsage) -> CacheReport:
    """What a call read from or wrote to the cache, and what the reads saved against full price."""
    try:
        info = get_model(usage.model)
        saved = usage.cache_read_tokens * (info.input_per_mtok - info.cache_read_per_mtok) / 1_000_000
    except KeyError:
        saved = None
    return CacheReport(usage.cache_read_tokens, usage.cache_write_tokens, usage.input_tokens, saved)


def ask_about_document(
    client: Client,
    document: str,
    questions: list[str],
    *,
    instructions: str = "Answer only from the document. Say so if it does not contain the answer.",
    model: str = DEFAULT_MODEL,
    ttl: str | None = None,
    retry: RetryPolicy = DEFAULT_RETRY,
    on_event: Emit = no_emit,
    ledger: UsageLedger | None = None,
) -> tuple[list[Reply], UsageLedger]:
    """Ask many questions about one document. The first call writes the cache; later calls read it."""
    ledger = ledger if ledger is not None else UsageLedger()
    replies = []
    for question in questions:
        request = layered_request(
            model=model,
            instructions=instructions,
            document=document,
            messages=[{"role": "user", "content": question}],  # the changing part comes last
            shared_ttl=ttl,
            document_ttl=ttl,
        )
        del request["cache_control"]  # independent questions: nobody would read a cached question again
        on_event(LoopEvent("turn", f"asking {model}: {question[:60]}"))
        message = call_with_retry(partial(send, client, request, ledger), retry, notify=retry_notifier(on_event))
        usage = CallUsage.from_message(model, message)
        ledger.add(usage)
        report = cache_report(usage)
        on_event(
            LoopEvent(
                "note",
                f"cache: read {report.read_tokens}, wrote {report.written_tokens}, "
                f"uncached {report.uncached_tokens} tokens"
                + (f", saved ~${report.saved_usd:.4f}" if report.saved_usd is not None else ""),
            )
        )
        replies.append(Reply(text_of(message), message, usage, model))
    return replies, ledger
