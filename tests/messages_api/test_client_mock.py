import json

import anthropic
import pytest
from pydantic import BaseModel

from claude_lab.config import Settings
from claude_lab.errors import FeatureDisabledError
from claude_lab.messages_api.client import get_client, is_mock
from claude_lab.messages_api.mock import MockAnthropic, api_error, sample_from_schema, text_reply


def test_no_key_gives_the_mock(messages_settings):
    assert is_mock(get_client(messages_settings))


def test_key_gives_the_real_client_without_sdk_retries():
    client = get_client(Settings(_env_file=None, anthropic_api_key="sk-ant-test"))
    assert isinstance(client, anthropic.Anthropic) and client.max_retries == 0


def test_sdk_flag_disables_the_messages_api(sdk_settings):
    with pytest.raises(FeatureDisabledError):
        get_client(sdk_settings)


def test_default_reply_is_a_real_message_object():
    m = MockAnthropic().messages.create(model="x", max_tokens=5, messages=[{"role": "user", "content": "hello"}])
    assert m.content[0].text.startswith("[mock]") and m.usage.input_tokens > 0


def test_script_is_consumed_in_order_and_exceptions_are_raised():
    mock = MockAnthropic([text_reply("one"), api_error(429)])
    kw = {"model": "x", "max_tokens": 5, "messages": [{"role": "user", "content": "q"}]}
    assert mock.messages.create(**kw).content[0].text == "one"
    with pytest.raises(anthropic.RateLimitError):
        mock.messages.create(**kw)


def test_schema_output_and_forced_tool_follow_the_schema():
    class Out(BaseModel):
        name: str
        n: int

    schema = Out.model_json_schema()
    mock = MockAnthropic()
    m = mock.messages.create(
        model="x",
        max_tokens=5,
        messages=[{"role": "user", "content": "q"}],
        output_config={"format": {"type": "json_schema", "schema": schema}},
    )
    Out.model_validate_json(m.content[0].text)
    tool = {"name": "rec", "description": "d", "input_schema": schema}
    t = mock.messages.create(
        model="x",
        max_tokens=5,
        messages=[{"role": "user", "content": "q"}],
        tools=[tool],
        tool_choice={"type": "tool", "name": "rec"},
    )
    Out.model_validate(t.content[0].input)


def test_sample_from_schema_handles_enums_and_optionals():
    assert sample_from_schema({"enum": ["a", "b"]}) == "a"
    assert sample_from_schema({"anyOf": [{"type": "null"}, {"type": "integer"}]}) == 1


def test_cache_simulation_writes_then_reads():
    mock = MockAnthropic()
    system = [{"type": "text", "text": "long " * 500, "cache_control": {"type": "ephemeral"}}]
    kw = {"model": "x", "max_tokens": 5, "system": system, "messages": [{"role": "user", "content": "q"}]}
    first, second = mock.messages.create(**kw), mock.messages.create(**kw)
    assert first.usage.cache_creation_input_tokens > 0 and first.usage.cache_read_input_tokens == 0
    assert second.usage.cache_read_input_tokens == first.usage.cache_creation_input_tokens


def test_stream_and_count_tokens():
    mock = MockAnthropic(["alpha beta gamma"])
    with mock.messages.stream(model="x", max_tokens=5, messages=[{"role": "user", "content": "q"}]) as s:
        assert "".join(s.text_stream) == "alpha beta gamma"
        assert s.get_final_message().stop_reason == "end_turn"
    assert mock.messages.count_tokens(model="x", messages=[{"role": "user", "content": "q" * 400}]).input_tokens >= 100


def test_api_error_carries_status_and_retry_after():
    err = api_error(429, retry_after=7)
    assert err.status_code == 429 and err.response.headers["retry-after"] == "7"
    assert isinstance(api_error(529), anthropic.OverloadedError)
    json.dumps({"ok": True})
