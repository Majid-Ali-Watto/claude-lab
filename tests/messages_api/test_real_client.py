"""The real anthropic client over a fake network: the mock would accept a parameter the SDK does not have."""

import json

import anthropic
import httpx2 as httpx
import pytest

from claude_lab.messages_api import batches, multimodal, retrieval, server_tools
from claude_lab.messages_api.context import compact
from claude_lab.messages_api.streaming import read_events, stream_reply
from claude_lab.messages_api.tools import ToolRegistry, run_tool_loop

MESSAGE = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-4-8", "stop_reason": "end_turn",
    "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
    "content": [
        {"type": "fallback", "from": {"model": "claude-opus-5-6"}, "to": {"model": "claude-opus-4-8"}},
        {"type": "text", "text": "hi"},
    ],
}  # fmt: skip
PAUSED = {**MESSAGE, "stop_reason": "pause_turn", "container": {"id": "c1", "expires_at": "2027-01-01T00:00:00Z"}}


@pytest.fixture
def api():
    """(client, requests, replies): replies are sent in order."""
    requests, replies = [], []

    def handle(request):
        requests.append(request)
        reply = replies.pop(0)
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    http = httpx.Client(transport=httpx.MockTransport(handle))
    return anthropic.Anthropic(api_key="test", max_retries=0, http_client=http), requests, replies


def test_web_loop_with_fallback_and_container(api):
    client, requests, replies = api
    replies += [PAUSED, MESSAGE]
    tools = [server_tools.web_search(), server_tools.web_fetch(), server_tools.code_execution()]
    result = run_tool_loop(client, ToolRegistry([]), "q", model="claude-opus-5-6", server_tools=tools, effort="low")
    first, second = (json.loads(r.content) for r in requests)
    assert first["fallbacks"] == "default" and "server-side-fallback" in requests[0].headers["anthropic-beta"]
    assert second["container"] == "c1" and result.text == "hi"
    marker = second["messages"][1]["content"][0]
    assert marker["from"] == {"model": "claude-opus-5-6"}  # not the Python name "from_"
    assert result.ledger.calls[0].model == "claude-opus-4-8"


def test_stream(api):
    client, requests, replies = api
    start = {"type": "message_start", "message": {**MESSAGE, "content": [], "stop_reason": None}}
    block = {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
    delta = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "yo"}}
    end = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}
    events = [start, block, delta, {"type": "content_block_stop", "index": 0}, end, {"type": "message_stop"}]
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    replies.append(httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body))
    messages = [{"role": "user", "content": "x"}]
    result = stream_reply(client, model="claude-sonnet-5-6", max_tokens=10, messages=messages)
    assert result.text == "yo" and result.message.stop_reason == "end_turn"
    assert "server-side-fallback" in requests[0].headers["anthropic-beta"]


def test_upload_and_delete(api, tmp_path):
    client, requests, replies = api
    (tmp_path / "a.txt").write_text("hello")
    stored = {"id": "file_1", "type": "file", "filename": "a.txt", "mime_type": "text/plain", "size_bytes": 5,
              "created_at": "2026-12-26T00:00:00Z", "downloadable": False}  # fmt: skip
    replies += [stored, {"id": "file_1", "type": "file_deleted"}]
    with multimodal.uploaded(client, tmp_path / "a.txt") as block:
        assert block["source"] == {"type": "file", "file_id": "file_1"}
    assert [r.method for r in requests] == ["POST", "DELETE"] and b"3600" in requests[0].content


def test_batch_results_and_compaction(api):
    client, requests, replies = api
    line = {"custom_id": "a", "result": {"type": "succeeded", "message": MESSAGE}}
    batch = {
        "id": "b1", "type": "message_batch", "processing_status": "ended", "results_url": "https://api.anthropic.com/r",
        "created_at": "2026-12-26T00:00:00Z", "expires_at": "2026-12-27T00:00:00Z", "ended_at": None,
        "archived_at": None, "cancel_initiated_at": None,
        "request_counts": {"processing": 0, "succeeded": 1, "errored": 0, "canceled": 0, "expired": 0},
    }  # fmt: skip
    replies += [batch, batch, batch, httpx.Response(200, text=json.dumps(line) + "\n"), MESSAGE]
    params = {"model": "claude-haiku-5-5", "max_tokens": 5, "messages": [{"role": "user", "content": "x"}]}
    report = batches.run_batch(client, [batches.BatchItem("a", params)])
    assert report.succeeded == {"a": "hi"} and report.ledger.calls[0].batch
    turn = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    tool = {"name": "t", "description": "d", "input_schema": {"type": "object"}}
    assert compact(client, turn * 3, tools=[tool])[0]["content"].count("hi") == 1
    assert json.loads(requests[-1].content)["tool_choice"] == {"type": "none"}


def sse(*events):
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def test_raw_events_end_at_message_stop_and_carry_the_stop_reason(api):
    client, _, replies = api
    start = {"type": "message_start", "message": {**MESSAGE, "content": [], "stop_reason": None}}
    blocks = [
        event
        for i, text in enumerate(("one ", "two"))
        for event in (
            {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": text}},
            {"type": "content_block_stop", "index": i},
        )
    ]
    cut = {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 7}}
    replies += [sse(start, *blocks, cut, {"type": "message_stop"}), sse(start, *blocks)]
    request = {"model": "claude-haiku-5-5", "max_tokens": 7, "messages": [{"role": "user", "content": "q"}]}

    shown = []
    got = read_events(client.messages.create(**request, stream=True), shown.append)
    assert got.text == "one two" == "".join(shown) and got.finished and got.output_tokens == 7
    assert got.stop_reason == "max_tokens" and not got.complete  # finished, but cut off
    broken = read_events(client.messages.create(**request, stream=True))
    assert broken.text == "one two" and not broken.finished


def test_search_results_are_a_valid_request(api):
    client, requests, replies = api
    location = {
        "type": "search_result_location", "cited_text": "30 days", "source": "h.md", "title": "Expenses",
        "search_result_index": 0, "start_block_index": 0, "end_block_index": 1,
    }  # fmt: skip
    replies.append({**MESSAGE, "content": [{"type": "text", "text": "30 days", "citations": [location]}]})
    got = retrieval.answer(client, {"h.md": "# Expenses\nWithin 30 days."}, "expenses?", mode="retrieve")
    assert got.cited == ['Expenses: "30 days"']
    assert json.loads(requests[0].content)["messages"][0]["content"][0]["type"] == "search_result"
