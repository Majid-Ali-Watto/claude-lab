import anthropic
import httpx2 as httpx
import pytest

from claude_lab.messages_api.basic import Assistant, as_param, text_of
from claude_lab.messages_api.mock import MockAnthropic, api_error, text_reply
from claude_lab.messages_api.resilience import RetryPolicy
from claude_lab.messages_api.streaming import stream_reply


def test_history_grows_and_system_prompt_is_sent():
    mock = MockAnthropic()
    bot = Assistant(mock, system="Be brief.")
    bot.ask("one")
    bot.ask("two")
    assert [m["role"] for m in mock.calls[1]["messages"]] == ["user", "assistant", "user"]
    assert mock.calls[0]["system"] == "Be brief." and len(bot.ledger.calls) == 2


def test_stop_sequences_and_effort():
    mock = MockAnthropic()
    Assistant(mock, stop_sequences=["END"], effort="low").ask("hi")
    call = mock.calls[0]
    assert call["stop_sequences"] == ["END"] and call["output_config"] == {"effort": "low"}
    assert "thinking" not in call  # a fixed budget is a 400 on every model in the catalog


def test_follow_ups_read_the_conversation_from_the_cache():
    mock = MockAnthropic()
    bot = Assistant(mock)
    bot.ask("one")
    bot.ask("two")
    assert "cache_control" not in mock.calls[0] and mock.calls[1]["cache_control"] == {"type": "ephemeral"}


def test_failed_or_refused_continuation_leaves_the_history_unchanged():
    cut = text_reply("part", stop_reason="max_tokens")
    bot = Assistant(MockAnthropic(["ok", api_error(400), cut, text_reply("no", stop_reason="refusal")]))
    bot.ask("fine")
    before = list(bot.history)
    with pytest.raises(anthropic.BadRequestError):
        bot.ask("fails")
    assert bot.history == before
    assert bot.ask("long", auto_continue=1).refused and bot.history == before


def test_auto_continue_joins_truncated_replies():
    mock = MockAnthropic([text_reply("part one ", stop_reason="max_tokens"), text_reply("part two")])
    reply = Assistant(mock).ask("long", auto_continue=2)
    assert reply.text == "part one part two" and not reply.truncated


def test_truncation_is_visible_without_auto_continue():
    reply = Assistant(MockAnthropic([text_reply("cut", stop_reason="max_tokens")])).ask("x")
    assert reply.truncated


def test_refusal_does_not_stay_in_history():
    bot = Assistant(MockAnthropic([text_reply("no", stop_reason="refusal")]))
    assert bot.ask("bad").refused and bot.history == []


def test_fallback_model_is_used_when_primary_is_overloaded():
    mock = MockAnthropic([api_error(529), api_error(529)])
    bot = Assistant(mock, model="primary", fallback_models=("backup",), retry=RetryPolicy(max_attempts=2, base_delay=0))
    reply = bot.ask("hi")
    assert reply.model == "backup"


def test_as_param_round_trip():
    m = text_reply("hello")
    assert (
        as_param(m) == {"role": "assistant", "content": [{"type": "text", "text": "hello"}]} and text_of(m) == "hello"
    )


def test_streaming_collects_text_and_final_message():
    seen = []
    out = stream_reply(
        MockAnthropic(["a b c"]),
        on_text=seen.append,
        model="x",
        max_tokens=5,
        messages=[{"role": "user", "content": "q"}],
    )
    assert out.complete and out.text == "a b c" and "".join(seen) == "a b c"


def test_streaming_can_be_cancelled_and_keeps_partial_text():
    count = []
    out = stream_reply(
        MockAnthropic(["one two three four"]),
        should_stop=lambda: count.append(1) or len(count) >= 2,
        model="x",
        max_tokens=5,
        messages=[{"role": "user", "content": "q"}],
    )
    assert out.cancelled and not out.complete and out.text == "one two "


@pytest.mark.parametrize(
    "error",
    [
        anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")),
        httpx.RemoteProtocolError("peer closed connection"),
        api_error(529),  # the API can also send an error event in the middle of a stream
    ],
)
def test_streaming_keeps_partial_text_when_the_stream_breaks(error):
    class Broken:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

        @property
        def text_stream(self):
            yield "partial "
            raise error

    class Client:
        class messages:
            stream = staticmethod(lambda **kw: Broken())

    out = stream_reply(Client(), model="x")
    assert out.text == "partial " and out.error and not out.complete


def test_streaming_error_before_any_text_is_raised():
    with pytest.raises(anthropic.AuthenticationError):
        stream_reply(MockAnthropic([api_error(401)]), model="x", max_tokens=5, messages=[])


def test_a_full_context_window_is_not_continued():
    mock = MockAnthropic([text_reply("cut", stop_reason="model_context_window_exceeded")])
    assert Assistant(mock).ask("long", auto_continue=2).truncated and len(mock.calls) == 1
