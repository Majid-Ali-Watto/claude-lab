"""Streaming: show text as it is generated, and stop early when asked."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import anthropic
import httpx2 as httpx
from anthropic.types import Message

from claude_lab.messages_api.client import Client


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
    **request: Any,
) -> StreamResult:
    """Collect a streamed reply. Partial text is kept if the connection drops or the caller cancels.

    Leaving the `with` block closes the connection, which stops generation (and the billing for it).
    """
    parts: list[str] = []
    try:
        with client.messages.stream(**request) as stream:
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
