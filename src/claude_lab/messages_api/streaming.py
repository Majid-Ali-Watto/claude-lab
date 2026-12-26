"""Streaming: show text as it is generated, and stop early when asked."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import anthropic
import httpx2 as httpx
from anthropic.types import Message, RawMessageStreamEvent

from claude_lab.messages_api.client import Client, prepare
from claude_lab.messages_api.resilience import DEFAULT_RETRY, RetryPolicy, call_with_retry


@dataclass
class StreamResult:
    text: str
    message: Message | None  # None when the stream was cancelled or broke before the end
    cancelled: bool = False
    error: Exception | None = None

    @property
    def complete(self) -> bool:
        return self.message is not None


def stream_reply(
    client: Client,
    *,
    on_text: Callable[[str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    retry: RetryPolicy = DEFAULT_RETRY,
    notify: Callable[[str], None] | None = None,
    **request: Any,
) -> StreamResult:
    """Collect a streamed reply. A failure before the first text is retried, later it would repeat text.

    Partial text is kept if the connection drops or the caller cancels.

    Leaving the `with` block closes the connection, which stops generation (and the billing for it).
    """
    endpoint, final = prepare(client, request)

    def once() -> StreamResult:
        parts: list[str] = []
        try:
            with endpoint.stream(**final) as stream:
                for chunk in stream.text_stream:
                    parts.append(chunk)
                    if on_text:
                        on_text(chunk)
                    if should_stop and should_stop():
                        return StreamResult("".join(parts), None, cancelled=True)
                return StreamResult("".join(parts), stream.get_final_message())
        except (anthropic.APIError, httpx.TransportError) as exc:  # dropped connection, or an error event mid-stream
            if not parts:
                raise  # nothing to keep: a bad key or request must look like an error, not an empty reply
            return StreamResult("".join(parts), None, error=exc)

    return call_with_retry(once, retry, notify=notify)


@dataclass
class RawStream:
    text: str = ""
    tool_inputs: dict[int, str] = field(default_factory=dict)  # block index -> JSON text, complete at its block stop
    stop_reason: str | None = None
    output_tokens: int = 0
    finished: bool = False  # message_stop arrived; without it the text is only a part

    @property
    def complete(self) -> bool:
        return self.finished and self.stop_reason in ("end_turn", "stop_sequence")


def read_events(events: Iterable[RawMessageStreamEvent], on_text: Callable[[str], None] | None = None) -> RawStream:
    """What the SDK's stream helper does inside, on the events of messages.create(stream=True).

    content_block_stop ends one block, not the reply. Only message_stop is the end, and the stop reason comes
    before it in message_delta: a reply cut off at max_tokens looks finished to code that does not read it.
    """
    out = RawStream()
    for event in events:
        match event.type:
            case "content_block_delta" if event.delta.type == "text_delta":
                out.text += event.delta.text
                if on_text:
                    on_text(event.delta.text)
            case "content_block_delta" if event.delta.type == "input_json_delta":
                out.tool_inputs[event.index] = out.tool_inputs.get(event.index, "") + event.delta.partial_json
            case "message_delta":
                out.stop_reason = event.delta.stop_reason
                out.output_tokens = event.usage.output_tokens  # a running total, not to be added up
            case "message_stop":
                out.finished = True
    return out
