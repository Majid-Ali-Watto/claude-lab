import anthropic
import httpx2 as httpx
import pytest

from claude_lab.common.usage import CallUsage, UsageLedger
from claude_lab.errors import BudgetExceededError
from claude_lab.messages_api.basic import Assistant
from claude_lab.messages_api.client import send
from claude_lab.messages_api.context import compact
from claude_lab.messages_api.demo_tools import build_demo_tools
from claude_lab.messages_api.mock import MockAnthropic, api_error, text_reply, tool_calls
from claude_lab.messages_api.resilience import ErrorKind, RetryPolicy, classify
from claude_lab.messages_api.streaming import stream_reply
from claude_lab.messages_api.structured import extract_json_schema
from claude_lab.messages_api.tools import ToolRegistry, run_tool_loop

FAST = RetryPolicy(base_delay=0, max_delay=0)
USER = [{"role": "user", "content": "hi"}]


def spent(usd=1.0):
    ledger = UsageLedger(max_cost_usd=0.5)
    ledger.add(CallUsage("claude-haiku-5-5", output_tokens=int(usd * 2_000_000)))
    return ledger


@pytest.mark.parametrize("model", ["claude-sonnet-5-6", "claude-opus-5-6", "claude-fable-5-2"])
def test_refusal_fallback_is_on_where_the_api_has_it(model):
    client = MockAnthropic()
    send(client, {"model": model, "messages": USER})
    assert client.calls[0]["fallbacks"] == "default" and client.calls[0]["betas"]


def test_haiku_gets_no_fallback_and_no_marker_blocks():
    client = MockAnthropic()
    marker = {"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}}
    history = [*USER, {"role": "assistant", "content": [marker, {"type": "text", "text": "x"}]}, *USER]
    send(client, {"model": "claude-haiku-5-5", "messages": history})
    assert "fallbacks" not in client.calls[0] and "betas" not in client.calls[0]
    assert [b["type"] for b in client.calls[0]["messages"][1]["content"]] == ["text"]


def test_reached_cap_stops_every_module_before_the_request():
    from pydantic import BaseModel

    class Out(BaseModel):
        x: int

    client = MockAnthropic()
    for call in (
        lambda: Assistant(client, ledger=spent()).ask("hi"),
        lambda: run_tool_loop(client, ToolRegistry(build_demo_tools()), "hi", ledger=spent()),
        lambda: extract_json_schema(client, Out, "hi", ledger=spent()),
    ):
        with pytest.raises(BudgetExceededError, match="LAB_MAX_COST_USD"):
            call()
    assert client.calls == []


def test_an_empty_ledger_passed_in_is_used_and_an_unknown_price_does_not_block():
    ledger = UsageLedger(max_cost_usd=0.5)
    run_tool_loop(MockAnthropic(), ToolRegistry([]), "hi", ledger=ledger, model="claude-future-9")
    assert len(ledger.calls) == 1
    ledger.check_budget()


def test_cost_counts_searches_batches_and_the_model_that_answered():
    assert CallUsage("claude-haiku-5-5", web_searches=2).cost_usd == pytest.approx(0.02)
    full = CallUsage("claude-opus-5-6", 1000, 1000)
    assert CallUsage("claude-opus-5-6", 1000, 1000, batch=True).cost_usd == pytest.approx(full.cost_usd / 2)
    assert (
        CallUsage.from_message("claude-opus-5-6", text_reply("x", model="claude-opus-4-8")).model == "claude-opus-4-8"
    )
    assert CallUsage.from_message("claude-opus-5-6", text_reply("x", model="other")).model == "claude-opus-5-6"


def test_stream_retries_before_the_first_text():
    client = MockAnthropic([api_error(529), "hello there"])
    notes = []
    result = stream_reply(client, retry=FAST, notify=notes.append, model="claude-haiku-5-5", messages=USER)
    assert result.text == "hello there" and len(notes) == 1


def test_error_event_inside_a_stream_is_retryable_by_its_type():
    response = httpx.Response(200, request=httpx.Request("POST", "https://x"))
    body = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    assert classify(anthropic.APIStatusError("busy", response=response, body=body)) is ErrorKind.RETRYABLE
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": "no"}}
    assert classify(anthropic.APIStatusError("no", response=response, body=body)) is ErrorKind.FATAL
    assert classify(httpx.ReadError("dropped")) is ErrorKind.RETRYABLE


def test_compacting_a_tool_chat_sends_the_tools_but_forbids_calls():
    registry = ToolRegistry(build_demo_tools())
    client = MockAnthropic([tool_calls(("calculator", {"expression": "1+1"})), "2", "b", "c", "the summary"])
    history: list = []
    for text in ("1+1?", "second", "third"):
        run_tool_loop(client, registry, text, history=history)
    ledger = UsageLedger()
    shorter = compact(client, history, tools=registry.definitions(), ledger=ledger)
    assert client.calls[-1]["tools"] and client.calls[-1]["tool_choice"] == {"type": "none"}
    assert "the summary" in shorter[0]["content"] and len(ledger.calls) == 1
