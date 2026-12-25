"""A stand-in for anthropic.Anthropic that needs no key and no network.

It returns real anthropic Message objects, so the code under test follows the same paths
as with the real API. It also simulates what the lab needs to show: forced tools, JSON
schema output, streaming, token counts, prompt-cache hits and batches.

By default it answers with a short echo. For exact control give it a script: a list of
replies (a Message, text, an exception or a callable) that are returned in order.
"""

import copy
import itertools
import json
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2 as httpx
from anthropic.types import Message, TextBlock, ToolUseBlock, Usage

MOCK_MODEL = "mock"
_ids = itertools.count(1)


def estimate_tokens(obj: Any) -> int:
    """Rough token count: one token per four characters."""
    return max(1, len(json.dumps(obj, default=str)) // 4)


# ---- builders for scripts and tests -------------------------------------------------------------------------------


def text_reply(
    text: str, *, stop_reason: Any = "end_turn", model: str = MOCK_MODEL, usage: Usage | None = None
) -> Message:
    return Message(
        id=f"msg_mock_{next(_ids)}",
        type="message",
        role="assistant",
        model=model,
        content=[TextBlock(type="text", text=text, citations=None)],
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=usage or Usage(input_tokens=10, output_tokens=max(1, len(text) // 4)),
    )


def tool_calls(*calls: tuple[str, dict], model: str = MOCK_MODEL) -> Message:
    """A reply asking for one or more tools at once (parallel tool use)."""
    blocks: Any = [
        ToolUseBlock(type="tool_use", id=f"toolu_mock_{next(_ids)}", name=name, input=args) for name, args in calls
    ]
    return Message(
        id=f"msg_mock_{next(_ids)}",
        type="message",
        role="assistant",
        model=model,
        content=blocks,
        stop_reason="tool_use",
        stop_sequence=None,
        usage=Usage(input_tokens=10, output_tokens=10),
    )


def api_error(
    status: int, *, retry_after: float | None = None, message: str = "mock error"
) -> anthropic.APIStatusError:
    """An API error with the class and headers the real API would give."""
    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, headers=headers, request=request, json={"error": {"message": message}})
    cls = {
        400: anthropic.BadRequestError,
        401: anthropic.AuthenticationError,
        403: anthropic.PermissionDeniedError,
        404: anthropic.NotFoundError,
        429: anthropic.RateLimitError,
        500: anthropic.InternalServerError,
        529: anthropic.OverloadedError,
    }.get(status, anthropic.APIStatusError)
    return cls(message, response=response, body=None)


def sample_from_schema(schema: dict) -> Any:
    """A minimal valid value for a JSON schema."""
    if "enum" in schema:
        return schema["enum"][0]
    if "anyOf" in schema:
        non_null = [s for s in schema["anyOf"] if s.get("type") != "null"]
        return sample_from_schema(non_null[0]) if non_null else None
    match schema.get("type"):
        case "object":
            return {k: sample_from_schema(v) for k, v in schema.get("properties", {}).items()}
        case "array":
            return [sample_from_schema(schema.get("items", {}))]
        case "integer":
            return int(schema.get("minimum", 1))
        case "number":
            return float(schema.get("minimum", 1))
        case "boolean":
            return True
        case _:
            return "mock"


# ---- the mock client ----------------------------------------------------------------------------------------------


class MockStream:
    """What `client.messages.stream(...)` returns: a context manager with text_stream."""

    def __init__(self, message: Message):
        self._message = message
        self.closed = False

    def __enter__(self) -> "MockStream":
        return self

    def __exit__(self, *exc) -> None:
        self.closed = True

    @property
    def text_stream(self) -> Iterator[str]:
        for block in self._message.content:
            if block.type == "text":
                words = block.text.split(" ")
                for i, word in enumerate(words):
                    yield word if i == len(words) - 1 else word + " "

    def get_final_message(self) -> Message:
        return self._message


class MockBatches:
    def __init__(self, owner: "MockAnthropic"):
        self._owner = owner
        self._batches: dict[str, dict] = {}

    def create(self, *, requests: list[dict]) -> SimpleNamespace:
        batch_id = f"msgbatch_mock_{next(_ids)}"
        self._batches[batch_id] = {"requests": requests, "polls": 0}
        return self._view(batch_id)

    def retrieve(self, batch_id: str) -> SimpleNamespace:
        self._batches[batch_id]["polls"] += 1
        return self._view(batch_id)

    def cancel(self, batch_id: str) -> SimpleNamespace:
        self._batches[batch_id]["canceled"] = True
        return self._view(batch_id)

    def results(self, batch_id: str) -> Iterator[SimpleNamespace]:
        for req in self._batches[batch_id]["requests"]:
            if req["custom_id"] in self._owner.batch_errors:
                error = SimpleNamespace(type="error", error=SimpleNamespace(type="invalid_request_error"))
                yield SimpleNamespace(custom_id=req["custom_id"], result=SimpleNamespace(type="errored", error=error))
                continue
            message = self._owner.messages._respond(req["params"])
            yield SimpleNamespace(custom_id=req["custom_id"], result=SimpleNamespace(type="succeeded", message=message))

    def _view(self, batch_id: str) -> SimpleNamespace:
        batch = self._batches[batch_id]
        done = batch["polls"] >= self._owner.batch_polls_until_done
        return SimpleNamespace(
            id=batch_id,
            processing_status="canceling" if batch.get("canceled") else ("ended" if done else "in_progress"),
            request_counts=SimpleNamespace(processing=0 if done else len(batch["requests"])),
        )


class MockFiles:
    """The Files API: remembers what is stored, so tests can check that uploads are deleted."""

    def __init__(self) -> None:
        self.stored: dict[str, str] = {}

    def upload(self, *, file: Any, expires_in_seconds: int | None = None) -> SimpleNamespace:
        file_id = f"file_mock_{next(_ids)}"
        self.stored[file_id] = file[0]
        return SimpleNamespace(id=file_id, filename=file[0])

    def delete(self, file_id: str) -> SimpleNamespace:
        del self.stored[file_id]
        return SimpleNamespace(id=file_id)


class MockMessages:
    def __init__(self, owner: "MockAnthropic"):
        self._owner = owner
        self._cached_prefixes: set[str] = set()
        self.batches = MockBatches(owner)

    # public API, same names as anthropic.Anthropic().messages
    def create(self, **kwargs: Any) -> Message:
        self._owner.calls.append(copy.deepcopy(kwargs))
        return self._respond(kwargs)

    def stream(self, **kwargs: Any) -> MockStream:
        self._owner.calls.append(copy.deepcopy(kwargs))
        return MockStream(self._respond(kwargs))

    def count_tokens(self, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            input_tokens=estimate_tokens([kwargs.get("system"), kwargs.get("tools"), kwargs["messages"]])
        )

    # internals
    def _respond(self, kw: dict) -> Message:
        script = self._owner.script
        reply = script.pop(0) if script else self._default(kw)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(kw)
        if isinstance(reply, str):
            reply = text_reply(reply)
        return self._with_usage(reply, kw)

    def _default(self, kw: dict) -> Message:
        schema = ((kw.get("output_config") or {}).get("format") or {}).get("schema")
        if schema:
            return text_reply(json.dumps(sample_from_schema(schema)))
        choice = kw.get("tool_choice") or {}
        if choice.get("type") == "tool":
            tool = next(t for t in kw["tools"] if t["name"] == choice["name"])
            return tool_calls((tool["name"], sample_from_schema(tool["input_schema"])))
        last = kw["messages"][-1]["content"]
        if isinstance(last, list) and any(b.get("type") == "tool_result" for b in last if isinstance(b, dict)):
            return text_reply("[mock] done")
        text = last if isinstance(last, str) else " ".join(b.get("text", "") for b in last if isinstance(b, dict))
        return text_reply(f"[mock] reply to: {text[:80]}")

    def _with_usage(self, message: Message, kw: dict) -> Message:
        """Fill in token counts and simulate prompt caching on the system prompt and tools."""
        prefix = json.dumps([kw.get("tools"), kw.get("system")], default=str)
        total = estimate_tokens([kw.get("tools"), kw.get("system"), kw["messages"]])
        usage = message.usage.model_copy()
        if "cache_control" in prefix or kw.get("cache_control"):
            prefix_tokens = estimate_tokens(prefix)
            if prefix in self._cached_prefixes:
                usage.cache_read_input_tokens = prefix_tokens
                usage.cache_creation_input_tokens = 0
            else:
                self._cached_prefixes.add(prefix)
                usage.cache_creation_input_tokens = prefix_tokens
                usage.cache_read_input_tokens = 0
            usage.input_tokens = max(total - prefix_tokens, 1)
        else:
            usage.input_tokens = total
        return message.model_copy(update={"usage": usage, "model": kw.get("model", message.model)})


class MockAnthropic:
    def __init__(
        self,
        script: list[Message | str | Exception | Callable[[dict], Message]] | None = None,
        *,
        batch_errors: set[str] | None = None,
        batch_polls_until_done: int = 1,
    ):
        self.script = list(script or [])
        self.calls: list[dict] = []  # every request, for assertions
        self.batch_errors = batch_errors or set()
        self.batch_polls_until_done = batch_polls_until_done
        self.messages = MockMessages(self)
        self.beta = SimpleNamespace(messages=self.messages)
        self.files = MockFiles()
